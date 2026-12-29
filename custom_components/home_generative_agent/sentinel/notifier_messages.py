"""
Localized fixed strings for Sentinel notification chrome.

Covers titles, subtitles, type labels, and the batch/digest/snooze
summary strings -- these are the pieces of a Sentinel notification
that are *not* LLM output: severity titles ("Security Alert"), finding-type labels
("Open entry while away"), subtitle templates, the burst-batch summary,
the daily digest, the permanent-snooze confirmation prompt, and the
actionable notification button titles. They
are built directly in ``notifier.py`` as Python string literals and
never pass through ``strings.json`` / ``translations/*.json`` (see
discussion on #523 / #531).

This module gives them the same "pick a language, fall back to
English" treatment as ``agent/pin_messages.py``, resolved from
``hass.config.language`` -- *not* ``CONF_SENTINEL_RESPONSE_LANGUAGE``,
which is a free-text LLM prompt fragment ("Czech", "please respond in
German") rather than a language code, and so is not usable as a table
key. Using ``hass.config.language`` also means these strings translate
automatically for a Czech-configured instance even if
``sentinel_response_language`` (the LLM explainer option) is left
unset.

The deterministic per-template mobile message bodies
(``_deterministic_mobile_message`` and friends in ``notifier.py``) are
localized here too, as fixed templates with named placeholders: figures,
units, and entity names are substituted verbatim, so a translation cannot
blur them (the concern behind the #523 review discussion).

The network / HA-security rule family builds its ``summary`` at evaluation
time without ``hass``. Rules whose sentence the notifier can rebuild from
the evidence (``_localized_network_summary``) take their stored English
from the ``summary_*`` templates here, so the English re-render is the
stored sentence; the list-bearing rules are still English-only (#956).

Add a new language by adding a key to ``_MESSAGES`` with the same set
of message ids as ``"en"``. Missing keys in a non-English language
fall back to the English string automatically.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

_MESSAGES: dict[str, dict[str, str]] = {
    "en": {
        "severity_title_high": "Security Alert",
        "severity_title_medium": "Home Alert",
        "severity_title_low": "Home Update",
        "type_open_entry_while_away": "Open entry while away",
        "type_open_entry_at_night": "Open entry at night",
        "type_open_any_window_at_night_while_away": "Window open at night",
        "type_motion_detected_at_night_while_away": "Motion at night while away",
        "type_motion_detected_while_away": "Motion while away",
        "type_unlocked_lock_at_night": "Door lock left unlocked",
        "type_camera_entry_unsecured": "Activity near unsecured entry",
        "type_alarm_disarmed_during_external_threat": (
            "Outdoor activity while alarm disarmed"
        ),
        "type_appliance_power_duration": "Appliance power duration",
        "type_appliance_away": "{appliance} running while away",
        "type_plug_on_while_away": "Plug left on while away",
        "type_low_battery_sensors": "Low battery",
        "type_entity_state_duration": "Unchanged too long",
        "type_motion_detected_at_night_while_alarm_disarmed": (
            "Motion at night, alarm disarmed"
        ),
        "type_unlabeled_rule": "Sentinel alert",
        "type_ha_sensitive_entity_exposed_without_pin": (
            "Sensitive entity exposed without PIN"
        ),
        "type_ha_new_admin_or_token": "New administrator or access token",
        "type_ha_long_lived_token_stale": "Old long-lived access token",
        "type_ha_failed_logins": "Failed login attempts",
        "type_ha_cloud_remote_ui_enabled": "Cloud remote access enabled",
        "type_ha_addon_exposed_port": "Add-on port exposed on host",
        "type_ha_addon_unprotected": "Add-on protection mode off",
        "type_ha_webhook_automation_public": "Public webhook automation",
        "type_ha_trusted_networks_bypass_login": "Trusted network login bypass",
        "type_ha_http_proxy_misconfigured": "IP banning disabled",
        "type_security_device_unavailable": "Security device unavailable",
        "type_network_unconfigured_discovered_device": "Unconfigured device discovered",
        "type_network_router_update_pending": "Router update available",
        "type_network_upnp_enabled": "UPnP enabled on router",
        "type_network_public_ip_changed": "Public IP address changed",
        "type_network_upnp_port_mapping_added": "New UPnP port mapping",
        "type_radio_new_device_joined": "New radio device joined",
        "type_network_unknown_device_joined": "New device on the network",
        "type_network_guest_client_present": "Untrusted device on the guest Wi-Fi",
        "type_network_client_usage_anomaly": "A device moved far more data than usual",
        "type_network_client_present_when": (
            "A device is on the network when it should not be"
        ),
        "type_network_client_absent_when": "A device is missing from the network",
        "type_network_posture_equals": "A router setting is at a value you watch for",
        "type_network_guest_network_idle": "Guest Wi-Fi left on unused",
        "type_network_wpa3_disabled": "WPA3 is off",
        "type_network_protection_disabled": "Router threat blocking is off",
        "type_network_ddns_enabled": "Dynamic DNS is on",
        "type_zwave_insecure_security_class": "Z-Wave device without S2 security",
        "type_zigbee_permit_join_open": "Zigbee pairing is open",
        "type_zwave_inclusion_active": "Z-Wave inclusion is active",
        "type_radio_coordinator_update_pending": "Radio coordinator update available",
        "type_alarm_state_mismatch": "Alarm state mismatch",
        "type_alarm_disarmed_open_entry": "Entry open, alarm disarmed",
        "type_baseline_deviation": "Unusual value",
        "type_time_of_day_anomaly": "Unusual for this time of day",
        "type_entity_staleness": "Data not updating",
        "type_lambda": "Custom rule alert",
        "type_motion_while_alarm_disarmed_and_home_present": (
            "Motion, alarm disarmed, someone home"
        ),
        "type_motion_without_camera_activity": "Motion without camera activity",
        "type_multiple_entries_open_count": "Several entries open",
        "type_open_entry_when_home": "Open entry while home",
        "type_sensor_threshold_condition": "Sensor above threshold",
        "type_sensor_threshold_condition_below": "Sensor below threshold",
        "type_unavailable_sensors": "Sensors unavailable",
        "type_unavailable_sensors_while_home": "Sensor unavailable while home",
        "type_unknown_person_camera_no_home": "Unknown person on camera while away",
        "type_unknown_person_camera_when_home": "Unknown person on camera while home",
        "type_pet_detected_at_night_no_occupancy": "Pet on camera at night while away",
        "type_unlocked_lock_when_home": "Door lock unlocked while home",
        "type_unlocked_lock_while_away": "Door lock unlocked while away",
        "subtitle_appliance_finished": "{appliance} finished",
        "subtitle_appliance_cycle_complete": "Appliance cycle complete",
        "subtitle_entry_open_alarm_disarmed": "{entry_name} open, alarm disarmed",
        "subtitle_power_deviation": "{appliance}: power {direction} than expected",
        "subtitle_reading_deviation": "{appliance}: reading {direction} than expected",
        "subtitle_entry_open": "{entity} open",
        "subtitle_motion_night_alarm_disarmed": (
            "{sensor}: motion at night, alarm disarmed"
        ),
        "subtitle_motion_alarm_disarmed_home": (
            "{sensor}: motion, alarm disarmed, someone home"
        ),
        "subtitle_motion_no_camera": "{sensor}: motion, no camera activity",
        "subtitle_motion_night_away": "{sensor}: motion at night while away",
        "subtitle_motion_away": "{sensor}: motion while away",
        "subtitle_state_open_for": "{entity} open for {duration}",
        "subtitle_state_unlocked_for": "{entity} unlocked for {duration}",
        "subtitle_state_unchanged_for": "{entity} unchanged for {duration}",
        "duration_hours_short": "{hours} h",
        "duration_minutes_short": "{minutes} min",
        "direction_lower": "lower",
        "direction_higher": "higher",
        "fallback_entry": "Entry",
        "fallback_sensor": "Sensor",
        "fallback_unknown_entity": "Unknown entity",
        "fallback_message": "{summary}: {entity}. {action_hint}",
        "persistent_fallback": "{summary} (severity {severity}) for {entities}. {hint}",
        "batch_title": "Home Update",
        "batch_message": "{count} home update{plural}: {type_summary}.",
        "batch_more": "\u2026and {count} more",
        "also_line": "Also: {names}",
        "also_unknown_person": "Unknown person on {camera}",
        "also_unknown_person_any": "Unknown person on camera",
        # Canary mode (#783): what auto-execution would have run, without acting.
        "canary_would_run": "Dry run: Sentinel would have run {actions} on {targets}.",
        # Automatic actions (#789): what Sentinel did by itself.
        "action_ran": "Sentinel ran {actions} on {targets}.",
        "action_tried": (
            "Sentinel tried {actions} on {targets}; it may not have worked."
        ),
        "action_unconfirmed": (
            "Sentinel ran {actions} on {targets}, but it does not report the change."
        ),
        "undo_done": "Turned back on: {targets}.",
        "undo_failed": "Could not turn back on: {targets}.",
        "undo_refused": "Undo is no longer available for this alert.",
        "undo_nothing": (
            "Nothing to undo: what Sentinel turned off is on again, or was "
            "switched since."
        ),
        # Execute on an alert with its own actions (#789): the stored calls,
        # made for the user who tapped.
        "execute_done": "Done: {actions} on {targets}.",
        "execute_unconfirmed": (
            "Ran {actions} on {targets}, but it does not report the change."
        ),
        "execute_failed": "{actions} on {targets} may not have worked.",
        "execute_needs_you": (
            "Not run from the alert: {actions} on {targets} needs you. Ask the "
            "agent, or do it in Home Assistant."
        ),
        "execute_unavailable": "Not run: {targets} cannot be reached now.",
        "execute_no_longer_due": (
            "Not run: someone is home, or the trip has ended, so {targets} "
            "can stay as they are."
        ),
        "execute_not_run": (
            "Not run: {actions} on {targets}. Do it in Home Assistant if it is "
            "still needed."
        ),
        "execute_presence_unknown": (
            "Not run: Sentinel cannot tell whether everyone is still away. Turn "
            "off {targets} in Home Assistant if they should be off."
        ),
        # After the targets of a dry-run or action line: why now (#789).
        "line_away": "{targets} (everyone away {minutes} min)",
        "also_more": "+{count} more",
        "condition_open_while_away": "open while away",
        "condition_open_while_home": "open while home",
        "condition_open_at_night": "open at night",
        "condition_alarm_disarmed": "alarm disarmed",
        "condition_open_too_long": "open too long",
        "condition_unlocked_too_long": "unlocked too long",
        "digest_title": "Sentinel Daily Digest",
        "digest_message": (
            "Sentinel: {count} alert{plural} in the last 24 h ({sev_summary})."
        ),
        "audit_report_title": "Security audit report",
        "trust_several": (
            "Trust the ones you recognize with the Sentinel trust device service."
        ),
        "audit_report_not_run": "Checks that could not run",
        "audit_report_notes": "Notes",
        "audit_report_other": "Other",
        "audit_report_truncated": (
            "truncated; run the run_network_audit service for the rest."
        ),
        "severity_word_high": "high",
        "severity_word_medium": "medium",
        "severity_word_low": "low",
        # Notification button titles (#965). The action id carries the
        # meaning; the title is only what the phone shows.
        "action_confirm": "Confirm",
        "action_cancel": "Cancel",
        "action_trust_device": "Trust device",
        "action_ask_agent": "Ask Agent",
        "action_arm_alarm": "Arm Alarm",
        "action_execute": "Execute",
        "action_undo": "Undo",
        "action_false_alarm": "False Alarm",
        "action_snooze_24h": "Snooze 24 h",
        "action_snooze_always": "Snooze Always",
        "type_camera_missing_snapshot_night_home": (
            "Camera without a snapshot at night while home"
        ),
        "type_phone_battery_low_at_night_home": (
            "Phone battery low at night while home"
        ),
        "type_vehicle_detected_near_camera_home": ("Vehicle on camera while home"),
        "type_unknown_person_camera_night_home": (
            "Unknown person on camera at night while home"
        ),
        "snooze_confirm_title": "Confirm permanent snooze",
        "snooze_confirm_message": (
            "Permanently suppress '{friendly}' alerts? "
            "This can only be undone from settings."
        ),
        # Deterministic notification bodies. These are fixed templates, so the
        # figures, units, and entity names stay exact; only the words around
        # them are localized (follow-up to #523).
        "body_a_camera": "A camera",
        "body_an_entry": "An entry",
        "body_appliance_power": (
            "{appliance} drew {power} {duration}, {threshold}. Check it."
        ),
        "body_plug_on_while_away": (
            "{plugs} is still on and everyone has been away at least {minutes} min."
        ),
        "body_plugs_on_while_away": (
            "{plugs} are still on and everyone has been away at least {minutes} min."
        ),
        "body_appliance_away": "{appliance} is using {power} and nobody is home.",
        "body_power_watts": "about {watts} W",
        "body_power_unknown": "high power",
        "body_duration_min": "for {minutes} min",
        "body_duration_unknown": "for an extended period",
        "body_threshold_min": "above the {minutes} min threshold",
        "body_threshold_unknown": "above the configured threshold",
        "body_alarm_camera_seen_ago": (
            "{camera} saw an unrecognized person {minutes} min ago."
        ),
        "body_alarm_camera_seen": "{camera} saw an unrecognized person.",
        "body_pet_seen_ago": (
            "{camera} saw a {animal} {minutes} min ago. Presence shows no one home."
        ),
        "body_pet_seen": "{camera} saw a {animal}. Presence shows no one home.",
        "animal_cat": "cat",
        "animal_kitten": "kitten",
        "animal_kitty": "kitty",
        "animal_dog": "dog",
        "animal_puppy": "puppy",
        "animal_rabbit": "rabbit",
        "animal_bunny": "bunny",
        "animal_hamster": "hamster",
        "animal_bird": "bird",
        "animal_parrot": "parrot",
        "animal_pet": "pet",
        "body_alarm_disarmed_since": "The alarm has been disarmed since {since}.",
        "body_alarm_disarmed_now": "The alarm is currently disarmed.",
        "body_alarm_cta": "Arm the alarm or view the camera.",
        "body_entry_alarm_since": "Alarm disarmed since {since}.",
        "body_entry_alarm_now": "Alarm is disarmed.",
        "body_entry_open_alarm": (
            "{entry} is open. {alarm} Close it or snooze if expected."
        ),
        "disarm_since_other_day": "{date} at {time}",
        "body_baseline_values": (
            "{appliance}: {cur}{unit} vs usual {base}{unit}{pct}. {cta}"
        ),
        "body_baseline_pct_above": "({pct}% above normal)",
        "body_baseline_pct_below": "({pct}% below normal)",
        "body_baseline_noval": "{appliance} {noun} {direction} normal. {cta}",
        "body_baseline_noval_pct": (
            "{appliance} {noun} {pct}% {direction} normal. {cta}"
        ),
        "body_dir_above": "above",
        "body_dir_below": "below",
        "body_noun_power": "power",
        "body_noun_reading": "reading",
        "body_cta_appliance": "Check appliance.",
        "body_cta_worth": "Worth checking.",
        "body_appliance_power_explained": (
            "{appliance} drew {power} {duration}, {threshold}. {note}"
        ),
        "body_hvac_expected": "Likely from {demand}{outdoor}.",
        "hvac_demand_heating": "heating",
        "hvac_demand_cooling": "cooling",
        "hvac_demand_heating_and_cooling": "heating and cooling",
        "hvac_outdoor": ", {temp} outside",
        "body_stale_person": (
            "{name}'s location tracking has been outdated for {age}. "
            "Check if their phone is on and reachable."
        ),
        "body_stale_sensor": (
            "{name} data has been outdated for {age}. Please check the sensor."
        ),
        "age_unknown": "an extended period",
        "age_day_one": "about 1 day",
        "age_days_few": "about {count} days",
        "age_days_many": "about {count} days",
        "age_hour_one": "about 1 hour",
        "age_hours_few": "about {count} hours",
        "age_hours_many": "about {count} hours",
        "summary_device_minutes": "{name} ({minutes} min)",
        "summary_security_devices_one": (
            "{count} security device unavailable longer than {minutes} minutes: "
            "{listed}."
        ),
        "summary_security_devices_few": (
            "{count} security devices unavailable longer than {minutes} minutes: "
            "{listed}."
        ),
        "summary_security_devices_many": (
            "{count} security devices unavailable longer than {minutes} minutes: "
            "{listed}."
        ),
        # Network / HA-security rule sentences (#956). The rules build their
        # stored English summary from these same templates (notif_msg(None,
        # ...)), so the English re-render and the stored sentence never drift.
        "summary_ha_cloud_remote_ui_enabled": (
            "Home Assistant Cloud remote access is enabled, so this instance is "
            "reachable from the internet."
        ),
        "summary_ha_failed_logins": (
            "Home Assistant recorded failed login attempts; see the 'Login attempt "
            "failed' notification for the source address."
        ),
        "summary_ha_trusted_networks_bypass_login": (
            "The trusted-networks auth provider allows login bypass: any device on "
            "the trusted network signs in without a password."
        ),
        "summary_ha_ip_ban_disabled": (
            "IP banning after failed logins is disabled, so repeated password "
            "guesses are never blocked."
        ),
        "summary_ha_no_login_threshold": (
            "No login-attempt threshold is configured, so IP banning never triggers "
            "after failed logins."
        ),
        "summary_network_public_ip_changed": (
            "Your home's public IP address changed since the last check. Remote "
            "access that relies on the old address (dynamic DNS, a VPN endpoint, a "
            "port forward you reach by IP) may stop working until it is updated."
        ),
        "summary_network_guest_network_idle_one": (
            "Your guest Wi-Fi network is on and no guest has connected for {days} "
            "day. A network nobody uses is one more way in."
        ),
        "summary_network_guest_network_idle_few": (
            "Your guest Wi-Fi network is on and no guest has connected for {days} "
            "days. A network nobody uses is one more way in."
        ),
        "summary_network_guest_network_idle_many": (
            "Your guest Wi-Fi network is on and no guest has connected for {days} "
            "days. A network nobody uses is one more way in."
        ),
        "summary_network_wpa3_disabled": (
            "WPA3 is turned off on your Wi-Fi network, so devices connect with the "
            "older WPA2 protection. WPA3 resists password guessing better."
        ),
        "summary_network_protection_disabled": (
            "Your router's malware and threat blocking is turned off, so devices on "
            "your network are not stopped from reaching known malicious sites."
        ),
        "summary_network_protection_and_ads_disabled": (
            "Your router's malware and threat blocking is turned off, so devices on "
            "your network are not stopped from reaching known malicious sites. Ad "
            "blocking is off as well."
        ),
        "summary_network_ddns_enabled": (
            "Dynamic DNS is on at your router, so your home network can be found "
            "from the internet by a fixed name even when its address changes. That "
            "is useful for remote access and unneeded otherwise."
        ),
        "summary_zwave_inclusion_active": (
            "A Z-Wave controller is including new devices."
        ),
        "summary_zwave_inclusion_active_away": (
            "A Z-Wave controller is including new devices while nobody is home."
        ),
        "summary_zigbee_permit_join_open": (
            "Zigbee2MQTT is accepting new devices (permit join is on: {ids})."
        ),
        "summary_zigbee_permit_join_open_away": (
            "Zigbee2MQTT is accepting new devices while nobody is home (permit join "
            "is on: {ids})."
        ),
        "summary_addons_exposed_one": (
            "{count} add-on listening on host ports, reachable by anything on your "
            "network: {listed}."
        ),
        "summary_addons_exposed_few": (
            "{count} add-ons listening on host ports, reachable by anything on your "
            "network: {listed}."
        ),
        "summary_addons_exposed_many": (
            "{count} add-ons listening on host ports, reachable by anything on your "
            "network: {listed}."
        ),
        "summary_addons_unprotected_one": (
            "{count} add-on running with protection mode off, which grants full "
            "access to the host system: {listed}."
        ),
        "summary_addons_unprotected_few": (
            "{count} add-ons running with protection mode off, which grants full "
            "access to the host system: {listed}."
        ),
        "summary_addons_unprotected_many": (
            "{count} add-ons running with protection mode off, which grants full "
            "access to the host system: {listed}."
        ),
        "summary_tokens_stale_one": (
            "{count} long-lived access token older than {age}: {listed}. Home "
            "Assistant cannot tell whether they are still used; consider rotating "
            "them."
        ),
        "summary_tokens_stale_few": (
            "{count} long-lived access tokens older than {age}: {listed}. Home "
            "Assistant cannot tell whether they are still used; consider rotating "
            "them."
        ),
        "summary_tokens_stale_many": (
            "{count} long-lived access tokens older than {age}: {listed}. Home "
            "Assistant cannot tell whether they are still used; consider rotating "
            "them."
        ),
        "summary_webhooks_public_one": (
            "{count} automation accepting webhooks from outside the local network: "
            "{listed}."
        ),
        "summary_webhooks_public_few": (
            "{count} automations accepting webhooks from outside the local network: "
            "{listed}."
        ),
        "summary_webhooks_public_many": (
            "{count} automations accepting webhooks from outside the local network: "
            "{listed}."
        ),
        "summary_router_updates_one": (
            "Router firmware {count} update available: {listed}."
        ),
        "summary_router_updates_few": (
            "Router firmware {count} updates available: {listed}."
        ),
        "summary_router_updates_many": (
            "Router firmware {count} updates available: {listed}."
        ),
        "summary_radio_updates_one": (
            "Radio coordinator or proxy firmware {count} update available: {listed}."
        ),
        "summary_radio_updates_few": (
            "Radio coordinator or proxy firmware {count} updates available: {listed}."
        ),
        "summary_radio_updates_many": (
            "Radio coordinator or proxy firmware {count} updates available: {listed}."
        ),
        "summary_discovered_devices_one": (
            "Home Assistant discovered {count} unconfigured device on your network: "
            "{listed}."
        ),
        "summary_discovered_devices_few": (
            "Home Assistant discovered {count} unconfigured devices on your network: "
            "{listed}."
        ),
        "summary_discovered_devices_many": (
            "Home Assistant discovered {count} unconfigured devices on your network: "
            "{listed}."
        ),
        "summary_guest_clients_one": (
            "{count} guest Wi-Fi device you have not trusted is connected while "
            "nobody is home: {listed}."
        ),
        "summary_guest_clients_few": (
            "{count} guest Wi-Fi devices you have not trusted are connected while "
            "nobody is home: {listed}."
        ),
        "summary_guest_clients_many": (
            "{count} guest Wi-Fi devices you have not trusted are connected while "
            "nobody is home: {listed}."
        ),
        "summary_age_days_one": "{days} days",
        "summary_age_days_few": "{days} days",
        "summary_age_days_many": "{days} days",
        "summary_item_days": "{name} ({days} d)",
        "summary_webhook_critical_item": "{name} (can unlock or open an entry)",
        "summary_discovered_item": "{name} ({handler} via {source})",
        "summary_and_more_one": "and {count} more",
        "summary_and_more_few": "and {count} more",
        "summary_and_more_many": "and {count} more",
        "summary_part_separator": "; ",
        "summary_sentence": "{text}.",
        "summary_new_admins_one": "new administrator account: {listed}",
        "summary_new_admins_few": "new administrator accounts: {listed}",
        "summary_new_admins_many": "new administrator accounts: {listed}",
        "summary_new_tokens_one": "new long-lived access token: {listed}",
        "summary_new_tokens_few": "new long-lived access tokens: {listed}",
        "summary_new_tokens_many": "new long-lived access tokens: {listed}",
        "summary_unknown_devices_plain_one": "New device on the network: {listed}.",
        "summary_unknown_devices_plain_few": "New devices on the network: {listed}.",
        "summary_unknown_devices_plain_many": "New devices on the network: {listed}.",
        "summary_unknown_devices_away_one": (
            "New device on the network while nobody is home: {listed}."
        ),
        "summary_unknown_devices_away_few": (
            "New devices on the network while nobody is home: {listed}."
        ),
        "summary_unknown_devices_away_many": (
            "New devices on the network while nobody is home: {listed}."
        ),
        "summary_unknown_devices_night_one": (
            "New device on the network at night: {listed}."
        ),
        "summary_unknown_devices_night_few": (
            "New devices on the network at night: {listed}."
        ),
        "summary_unknown_devices_night_many": (
            "New devices on the network at night: {listed}."
        ),
        "summary_radio_new_devices_plain_one": "New radio device joined: {listed}.",
        "summary_radio_new_devices_plain_few": "New radio devices joined: {listed}.",
        "summary_radio_new_devices_plain_many": "New radio devices joined: {listed}.",
        "summary_radio_new_devices_away_one": (
            "New radio device joined while nobody is home: {listed}."
        ),
        "summary_radio_new_devices_away_few": (
            "New radio devices joined while nobody is home: {listed}."
        ),
        "summary_radio_new_devices_away_many": (
            "New radio devices joined while nobody is home: {listed}."
        ),
        "summary_zwave_class_none": "no security",
        "summary_zwave_class_s0": "legacy S0 security",
        "summary_zwave_class_item": "{name} ({label})",
        "summary_zwave_security_devices_one": (
            "Z-Wave security device without S2: {listed}"
        ),
        "summary_zwave_security_devices_few": (
            "Z-Wave security devices without S2: {listed}"
        ),
        "summary_zwave_security_devices_many": (
            "Z-Wave security devices without S2: {listed}"
        ),
        "summary_zwave_s0_devices_one": "Z-Wave device on legacy S0 security: {listed}",
        "summary_zwave_s0_devices_few": (
            "Z-Wave devices on legacy S0 security: {listed}"
        ),
        "summary_zwave_s0_devices_many": (
            "Z-Wave devices on legacy S0 security: {listed}"
        ),
        "summary_upnp_router": "Your router",
        "summary_upnp_router_named": "Your router ({names})",
        "summary_upnp_how_ssdp": (
            "is advertising UPnP (Internet Gateway Device) on your network"
        ),
        "summary_upnp_how_integration": "is answering the UPnP/IGD integration",
        "summary_upnp_how_discovery_flow": (
            "was discovered by Home Assistant as a UPnP gateway"
        ),
        "summary_upnp_how_eero": "has UPnP turned on in its settings",
        "summary_upnp_enabled": (
            "{subject} {how}. UPnP lets devices on your network open ports to the "
            "internet without asking you, unless the router restricts it."
        ),
        "summary_upnp_enabled_with_mappings": "{sentence} {mappings}",
        "summary_upnp_open_mappings_one": (
            "{count} port mapping is currently open through UPnP."
        ),
        "summary_upnp_open_mappings_few": (
            "{count} port mappings are currently open through UPnP."
        ),
        "summary_upnp_open_mappings_many": (
            "{count} port mappings are currently open through UPnP."
        ),
        "summary_upnp_added_one": (
            "{count} new port mapping was opened through UPnP since the last check. "
            "A device on your network asked the router to make it reachable from the "
            "internet."
        ),
        "summary_upnp_added_few": (
            "{count} new port mappings were opened through UPnP since the last "
            "check. A device on your network asked the router to make it reachable "
            "from the internet."
        ),
        "summary_upnp_added_many": (
            "{count} new port mappings were opened through UPnP since the last "
            "check. A device on your network asked the router to make it reachable "
            "from the internet."
        ),
        "summary_upnp_added_total_one": (
            "{count} new port mapping was opened through UPnP since the last check "
            "({total} open in total). A device on your network asked the router to "
            "make it reachable from the internet."
        ),
        "summary_upnp_added_total_few": (
            "{count} new port mappings were opened through UPnP since the last check "
            "({total} open in total). A device on your network asked the router to "
            "make it reachable from the internet."
        ),
        "summary_upnp_added_total_many": (
            "{count} new port mappings were opened through UPnP since the last check "
            "({total} open in total). A device on your network asked the router to "
            "make it reachable from the internet."
        ),
        "summary_upnp_mappings_one": "{count} mapping",
        "summary_upnp_mappings_few": "{count} mappings",
        "summary_upnp_mappings_many": "{count} mappings",
        "summary_usage_upload_ratio": (
            "{name} has uploaded {current} so far today, about {times}x its usual "
            "{usual} by this hour."
        ),
        "summary_usage_upload_zero": (
            "{name} has uploaded {current} so far today, when it usually has moved "
            "nothing by this hour."
        ),
        "summary_usage_download_ratio": (
            "{name} has downloaded {current} so far today, about {times}x its usual "
            "{usual} by this hour."
        ),
        "summary_usage_download_zero": (
            "{name} has downloaded {current} so far today, when it usually has moved "
            "nothing by this hour."
        ),
        "summary_sensitive_exposed_one": (
            "{count} sensitive entity exposed: {parts}.{holds}"
        ),
        "summary_sensitive_exposed_few": (
            "{count} sensitive entities exposed: {parts}.{holds}"
        ),
        "summary_sensitive_exposed_many": (
            "{count} sensitive entities exposed: {parts}.{holds}"
        ),
        "summary_sensitive_part_plain": "{ids} to {assistant}",
        "summary_sensitive_part_no_pin": (
            "{ids} to {assistant} with no Critical Action PIN"
        ),
        "summary_sensitive_part_outside_one": (
            "{ids} to {assistant}, where the Critical Action PIN does not cover the "
            "pipeline agent {agents}"
        ),
        "summary_sensitive_part_outside_few": (
            "{ids} to {assistant}, where the Critical Action PIN does not cover the "
            "pipeline agents {agents}"
        ),
        "summary_sensitive_part_outside_many": (
            "{ids} to {assistant}, where the Critical Action PIN does not cover the "
            "pipeline agents {agents}"
        ),
        "summary_sensitive_part_unverified": (
            "{ids} to {assistant}, where Critical Action PIN coverage could not be "
            "verified"
        ),
        "summary_sensitive_group_holds": " {group} holds {members}.",
        "summary_sensitive_relay_moves": " {relay} moves {members}.",
        "action_hint_high": "Urgent: check and secure it now.",
        "action_hint_medium": "Check soon and secure it if unexpected.",
        "action_hint_low": "Review when convenient.",
    },
    "cs": {
        "severity_title_high": "Bezpečnostní výstraha",
        "severity_title_medium": "Upozornění z domova",
        "severity_title_low": "Novinka z domova",
        "type_open_entry_while_away": "Otevřený vstup v nepřítomnosti",
        "type_open_entry_at_night": "Otevřený vstup v noci",
        "type_open_any_window_at_night_while_away": "Otevřené okno v noci",
        "type_motion_detected_at_night_while_away": ("Pohyb v noci v nepřítomnosti"),
        "type_motion_detected_while_away": "Pohyb v nepřítomnosti",
        "type_unlocked_lock_at_night": "Zámek ponechán odemčený",
        "type_camera_entry_unsecured": "Pohyb u nezajištěného vstupu",
        "type_alarm_disarmed_during_external_threat": (
            "Pohyb venku při vypnutém alarmu"
        ),
        "type_appliance_power_duration": "Doba provozu spotřebiče",
        "type_appliance_away": "{appliance}: běží v nepřítomnosti",
        "type_plug_on_while_away": "Zapnutá zásuvka v nepřítomnosti",
        "type_low_battery_sensors": "Slabá baterie",
        "type_entity_state_duration": "Příliš dlouho beze změny",
        "type_motion_detected_at_night_while_alarm_disarmed": (
            "Pohyb v noci při vypnutém alarmu"
        ),
        "type_unlabeled_rule": "Upozornění Sentinelu",
        "type_ha_sensitive_entity_exposed_without_pin": (
            "Citlivá entita zpřístupněna bez PIN"
        ),
        "type_ha_new_admin_or_token": "Nový administrátor nebo přístupový token",
        "type_ha_long_lived_token_stale": "Starý dlouhodobý přístupový token",
        "type_ha_failed_logins": "Neúspěšné pokusy o přihlášení",
        "type_ha_cloud_remote_ui_enabled": "Vzdálený přístup přes cloud je zapnutý",
        "type_ha_addon_exposed_port": "Port doplňku vystaven na hostiteli",
        "type_ha_addon_unprotected": "Ochranný režim doplňku vypnutý",
        "type_ha_webhook_automation_public": "Veřejná webhook automatizace",
        "type_ha_trusted_networks_bypass_login": (
            "Obejití přihlášení z důvěryhodné sítě"
        ),
        "type_ha_http_proxy_misconfigured": "Blokování IP adres vypnuté",
        "type_security_device_unavailable": "Bezpečnostní zařízení nedostupné",
        "type_network_unconfigured_discovered_device": (
            "Nalezeno nenakonfigurované zařízení"
        ),
        "type_network_router_update_pending": "K dispozici aktualizace routeru",
        "type_network_upnp_enabled": "UPnP zapnuté na routeru",
        "type_network_public_ip_changed": "Veřejná IP adresa se změnila",
        "type_network_upnp_port_mapping_added": "Nové mapování portu přes UPnP",
        "type_radio_new_device_joined": "Připojeno nové rádiové zařízení",
        "type_network_unknown_device_joined": "Nové zařízení v síti",
        "type_network_guest_client_present": "Neověřené zařízení na hostovské Wi-Fi",
        "type_network_client_usage_anomaly": (
            "Zařízení přeneslo mnohem více dat než obvykle"
        ),
        "type_network_client_present_when": "Zařízení je v síti, když by nemělo být",
        "type_network_client_absent_when": "Zařízení v síti chybí",
        "type_network_posture_equals": (
            "Nastavení routeru má hodnotu, kterou sledujete"
        ),
        "type_network_guest_network_idle": "Hostovská Wi-Fi zapnutá bez využití",
        "type_network_wpa3_disabled": "WPA3 je vypnuto",
        "type_network_protection_disabled": "Blokování hrozeb na routeru je vypnuto",
        "type_network_ddns_enabled": "Dynamické DNS je zapnuto",
        "type_zwave_insecure_security_class": "Zařízení Z-Wave bez zabezpečení S2",
        "type_zigbee_permit_join_open": "Párování Zigbee je otevřené",
        "type_zwave_inclusion_active": "Začleňování Z-Wave je aktivní",
        "type_radio_coordinator_update_pending": (
            "K dispozici aktualizace rádiového koordinátoru"
        ),
        "type_alarm_state_mismatch": "Stav alarmu neodpovídá přítomnosti",
        "type_alarm_disarmed_open_entry": "Otevřený vstup při vypnutém alarmu",
        "type_baseline_deviation": "Neobvyklá hodnota",
        "type_time_of_day_anomaly": "Neobvyklé pro tuto denní dobu",
        "type_entity_staleness": "Data se neaktualizují",
        "type_lambda": "Upozornění vlastního pravidla",
        "type_motion_while_alarm_disarmed_and_home_present": (
            "Pohyb při vypnutém alarmu, někdo je doma"
        ),
        "type_motion_without_camera_activity": "Pohyb bez aktivity kamery",
        "type_multiple_entries_open_count": "Otevřeno více vstupů",
        "type_open_entry_when_home": "Otevřený vstup v přítomnosti",
        "type_sensor_threshold_condition": "Senzor překročil práh",
        "type_sensor_threshold_condition_below": "Senzor klesl pod práh",
        "type_unavailable_sensors": "Senzory nedostupné",
        "type_unavailable_sensors_while_home": "Senzor nedostupný v přítomnosti",
        "type_unknown_person_camera_no_home": (
            "Neznámá osoba na kameře v nepřítomnosti"
        ),
        "type_unknown_person_camera_when_home": (
            "Neznámá osoba na kameře v přítomnosti"
        ),
        "type_pet_detected_at_night_no_occupancy": (
            "Zvíře na kameře v noci v nepřítomnosti"
        ),
        "type_unlocked_lock_when_home": "Zámek odemčený v přítomnosti",
        "type_unlocked_lock_while_away": "Zámek odemčený v nepřítomnosti",
        "subtitle_appliance_finished": "{appliance} dokončeno",
        "subtitle_appliance_cycle_complete": "Cyklus spotřebiče dokončen",
        "subtitle_entry_open_alarm_disarmed": "{entry_name} otevřeno, alarm vypnutý",
        "subtitle_power_deviation": "{appliance}: odběr {direction}, než se čekalo",
        "subtitle_reading_deviation": (
            "{appliance}: hodnota {direction}, než se čekalo"
        ),
        "subtitle_entry_open": "{entity}: otevřeno",
        "subtitle_motion_night_alarm_disarmed": (
            "{sensor}: pohyb v noci při vypnutém alarmu"
        ),
        "subtitle_motion_alarm_disarmed_home": (
            "{sensor}: pohyb při vypnutém alarmu, někdo je doma"
        ),
        "subtitle_motion_no_camera": "{sensor}: pohyb bez aktivity kamery",
        "subtitle_motion_night_away": "{sensor}: pohyb v noci v nepřítomnosti",
        "subtitle_motion_away": "{sensor}: pohyb v nepřítomnosti",
        "subtitle_state_open_for": "{entity}: otevřeno {duration}",
        "subtitle_state_unlocked_for": "{entity}: odemčeno {duration}",
        "subtitle_state_unchanged_for": "{entity}: beze změny {duration}",
        "duration_hours_short": "{hours} h",
        "duration_minutes_short": "{minutes} min",
        "direction_lower": "nižší",
        "direction_higher": "vyšší",
        "fallback_entry": "Vstup",
        "fallback_sensor": "Senzor",
        "fallback_unknown_entity": "Neznámá entita",
        "fallback_message": "{summary}: {entity}. {action_hint}",
        "persistent_fallback": (
            "{summary} (závažnost {severity}) pro {entities}. {hint}"
        ),
        "batch_title": "Novinka z domova",
        # Count in brackets: "novinka/novinky/novinek" changes with the count
        # (1, 2-4, 5+), and "{count} novinek" was wrong for 1-4 (#965).
        "batch_message": "Novinky z domova ({count}): {type_summary}.",
        "batch_more": "\u2026a dal\u0161\u00edch {count}",
        "also_line": "Také: {names}",
        "also_unknown_person": "Neznámá osoba na kameře {camera}",
        "also_unknown_person_any": "Neznámá osoba na kameře",
        "canary_would_run": (
            "Zkušební režim: Sentinel by spustil {actions} pro {targets}."
        ),
        "action_ran": "Sentinel spustil {actions} pro {targets}.",
        "action_tried": (
            "Sentinel zkusil {actions} pro {targets}; nemuselo se to podařit."
        ),
        "action_unconfirmed": (
            "Sentinel spustil {actions} pro {targets}, ale změna se neprojevila."
        ),
        "undo_done": "Znovu zapnuto: {targets}.",
        "undo_failed": "Nepodařilo se znovu zapnout: {targets}.",
        "undo_refused": "Vrácení už pro toto upozornění není k dispozici.",
        "undo_nothing": (
            "Není co vrátit: co Sentinel vypnul, je znovu zapnuté, nebo to "
            "mezitím někdo přepnul."
        ),
        "execute_done": "Hotovo: {actions} pro {targets}.",
        "execute_unconfirmed": (
            "Spuštěno {actions} pro {targets}, ale změna se neprojevila."
        ),
        "execute_failed": "{actions} pro {targets} se nemuselo podařit.",
        "execute_needs_you": (
            "Z upozornění nespuštěno: {actions} pro {targets} vyžaduje vás. "
            "Zeptejte se agenta, nebo to udělejte v Home Assistantu."
        ),
        "execute_unavailable": "Nespuštěno: {targets} teď není dostupné.",
        "execute_no_longer_due": (
            "Nespuštěno: někdo je doma nebo cesta skončila, {targets} může "
            "zůstat, jak je."
        ),
        "execute_not_run": (
            "Nespuštěno: {actions} pro {targets}. Pokud je to stále potřeba, "
            "udělejte to v Home Assistantu."
        ),
        "execute_presence_unknown": (
            "Nespuštěno: Sentinel neví, zda jsou všichni stále pryč. Pokud má "
            "být {targets} vypnuté, vypněte to v Home Assistantu."
        ),
        "line_away": "{targets} (všichni pryč {minutes} min)",
        "also_more": "+{count} další",
        "condition_open_while_away": "otevřeno v nepřítomnosti",
        "condition_open_while_home": "otevřeno v přítomnosti",
        "condition_open_at_night": "otevřeno v noci",
        "condition_alarm_disarmed": "alarm vypnutý",
        "condition_open_too_long": "otevřeno příliš dlouho",
        "condition_unlocked_too_long": "odemčeno příliš dlouho",
        "digest_title": "Denní přehled Sentinelu",
        "digest_message": (
            "Sentinel: {count} upozornění za posledních 24 h ({sev_summary})."
        ),
        "audit_report_title": "Zpráva z bezpečnostního auditu",
        "trust_several": (
            "Ta, která znáte, označte jako důvěryhodná službou Sentinel trust device."
        ),
        "audit_report_not_run": "Kontroly, které nebylo možné provést",
        "audit_report_notes": "Poznámky",
        "audit_report_other": "Ostatní",
        "audit_report_truncated": (
            "zkráceno; zbytek získáte službou run_network_audit."
        ),
        "severity_word_high": "vysoká",
        "severity_word_medium": "střední",
        "severity_word_low": "nízká",
        "action_confirm": "Potvrdit",
        "action_cancel": "Zrušit",
        "action_trust_device": "Důvěřovat zařízení",
        "action_ask_agent": "Zeptat se agenta",
        "action_arm_alarm": "Zastřežit alarm",
        "action_execute": "Provést",
        "action_undo": "Vrátit zpět",
        "action_false_alarm": "Planý poplach",
        "action_snooze_24h": "Ztlumit na 24 h",
        "action_snooze_always": "Ztlumit trvale",
        "type_camera_missing_snapshot_night_home": (
            "Kamera bez snímku v noci v přítomnosti"
        ),
        "type_phone_battery_low_at_night_home": (
            "Slabá baterie telefonu v noci v přítomnosti"
        ),
        "type_vehicle_detected_near_camera_home": ("Vozidlo na kameře v přítomnosti"),
        "type_unknown_person_camera_night_home": (
            "Neznámá osoba na kameře v noci v přítomnosti"
        ),
        "snooze_confirm_title": "Potvrdit trvalé ztlumení",
        "snooze_confirm_message": (
            "Trvale potlačit upozornění typu '{friendly}'? "
            "Lze vrátit zpět pouze v nastavení."
        ),
        "body_a_camera": "Kamera",
        "body_an_entry": "Vstup",
        "body_appliance_power": (
            "{appliance}: {power}, {duration} ({threshold}). Zkontrolujte spotřebič."
        ),
        "body_plug_on_while_away": (
            "{plugs}: stále zapnuto, všichni jsou pryč nejméně {minutes} min."
        ),
        "body_plugs_on_while_away": (
            "{plugs}: stále zapnuto, všichni jsou pryč nejméně {minutes} min."
        ),
        "body_appliance_away": "{appliance}: {power}, nikdo není doma.",
        "body_power_watts": "odběr asi {watts} W",
        "body_power_unknown": "vysoký odběr",
        "body_duration_min": "trvá {minutes} min",
        "body_duration_unknown": "trvá delší dobu",
        "body_threshold_min": "limit {minutes} min",
        "body_threshold_unknown": "přes nastavený limit",
        "body_alarm_camera_seen_ago": "{camera}: neznámá osoba před {minutes} min.",
        "body_alarm_camera_seen": "{camera}: neznámá osoba.",
        "body_pet_seen_ago": (
            "{camera}: {animal} před {minutes} min. Podle přítomnosti nikdo není doma."
        ),
        "body_pet_seen": "{camera}: {animal}. Podle přítomnosti nikdo není doma.",
        "animal_cat": "kočka",
        "animal_kitten": "kotě",
        "animal_kitty": "kočička",
        "animal_dog": "pes",
        "animal_puppy": "štěně",
        "animal_rabbit": "králík",
        "animal_bunny": "králíček",
        "animal_hamster": "křeček",
        "animal_bird": "pták",
        "animal_parrot": "papoušek",
        "animal_pet": "zvíře",
        "body_alarm_disarmed_since": "Alarm je vypnutý od {since}.",
        "body_alarm_disarmed_now": "Alarm je teď vypnutý.",
        "body_alarm_cta": "Zapněte alarm nebo si prohlédněte kameru.",
        "body_entry_alarm_since": "Alarm vypnutý od {since}.",
        "body_entry_alarm_now": "Alarm je vypnutý.",
        "body_entry_open_alarm": (
            "{entry}: otevřeno. {alarm} "
            "Zavřete to, nebo ztlumte upozornění, pokud je to v pořádku."
        ),
        "disarm_since_other_day": "{date} v {time}",
        "body_baseline_values": (
            "{appliance}: {cur}{unit} oproti obvyklým {base}{unit}{pct}. {cta}"
        ),
        "body_baseline_pct_above": "({pct} % nad normálem)",
        "body_baseline_pct_below": "({pct} % pod normálem)",
        "body_baseline_noval": "{appliance}: {noun} {direction} normálem. {cta}",
        "body_baseline_noval_pct": (
            "{appliance}: {noun} {pct} % {direction} normálem. {cta}"
        ),
        "body_dir_above": "nad",
        "body_dir_below": "pod",
        "body_noun_power": "odběr",
        "body_noun_reading": "hodnota",
        "body_cta_appliance": "Zkontrolujte spotřebič.",
        "body_cta_worth": "Stojí za kontrolu.",
        "body_appliance_power_explained": (
            "{appliance}: {power}, {duration} ({threshold}). {note}"
        ),
        "body_hvac_expected": "Nejspíš kvůli {demand}{outdoor}.",
        "hvac_demand_heating": "vytápění",
        "hvac_demand_cooling": "chlazení",
        "hvac_demand_heating_and_cooling": "vytápění a chlazení",
        "hvac_outdoor": ", venku {temp}",
        "body_stale_person": (
            "Poloha osoby {name} se neaktualizuje už {age}. "
            "Zkontrolujte, zda je telefon zapnutý a dostupný."
        ),
        "body_stale_sensor": (
            "Data senzoru {name} se neaktualizují už {age}. Zkontrolujte senzor."
        ),
        "age_unknown": "delší dobu",
        "age_day_one": "asi 1 den",
        "age_days_few": "asi {count} dny",
        "age_days_many": "asi {count} dní",
        "age_hour_one": "asi 1 hodinu",
        "age_hours_few": "asi {count} hodiny",
        "age_hours_many": "asi {count} hodin",
        "summary_device_minutes": "{name} ({minutes} min)",
        "summary_security_devices_one": (
            "{count} bezpečnostní zařízení nedostupné déle než {minutes} min: {listed}."
        ),
        "summary_security_devices_few": (
            "{count} bezpečnostní zařízení nedostupná déle než {minutes} min: {listed}."
        ),
        "summary_security_devices_many": (
            "{count} bezpečnostních zařízení nedostupných déle než {minutes} min: "
            "{listed}."
        ),
        "summary_ha_cloud_remote_ui_enabled": (
            "Vzdálený přístup přes Home Assistant Cloud je zapnutý, takže tato "
            "instance je dostupná z internetu."
        ),
        "summary_ha_failed_logins": (
            "Home Assistant zaznamenal neúspěšné pokusy o přihlášení; adresu, odkud "
            "přišly, najdete v oznámení 'Login attempt failed'."
        ),
        "summary_ha_trusted_networks_bypass_login": (
            "Poskytovatel ověřování trusted_networks umožňuje obejít přihlášení: "
            "každé zařízení v důvěryhodné síti se přihlásí bez hesla."
        ),
        "summary_ha_ip_ban_disabled": (
            "Blokování IP adres po neúspěšných přihlášeních je vypnuté, takže "
            "opakované hádání hesla se nikdy nezablokuje."
        ),
        "summary_ha_no_login_threshold": (
            "Není nastaven limit pokusů o přihlášení, takže se blokování IP adres po "
            "neúspěšných přihlášeních nikdy nespustí."
        ),
        "summary_network_public_ip_changed": (
            "Veřejná IP adresa vaší domácnosti se od poslední kontroly změnila. "
            "Vzdálený přístup, který spoléhá na starou adresu (dynamické DNS, "
            "koncový bod VPN, přesměrování portu, ke kterému se připojujete přes "
            "IP), může přestat fungovat, dokud ho neaktualizujete."
        ),
        "summary_network_guest_network_idle_one": (
            "Vaše síť Wi-Fi pro hosty je zapnutá a žádný host se k ní nepřipojil už "
            "{days} den. Síť, kterou nikdo nepoužívá, je jen další cesta dovnitř."
        ),
        "summary_network_guest_network_idle_few": (
            "Vaše síť Wi-Fi pro hosty je zapnutá a žádný host se k ní nepřipojil už "
            "{days} dny. Síť, kterou nikdo nepoužívá, je jen další cesta dovnitř."
        ),
        "summary_network_guest_network_idle_many": (
            "Vaše síť Wi-Fi pro hosty je zapnutá a žádný host se k ní nepřipojil už "
            "{days} dní. Síť, kterou nikdo nepoužívá, je jen další cesta dovnitř."
        ),
        "summary_network_wpa3_disabled": (
            "WPA3 je ve vaší síti Wi-Fi vypnuté, takže se zařízení připojují se "
            "starším zabezpečením WPA2. WPA3 lépe odolává hádání hesla."
        ),
        "summary_network_protection_disabled": (
            "Ochrana routeru proti malwaru a hrozbám je vypnutá, takže zařízením ve "
            "vaší síti nic nebrání v přístupu na známé škodlivé weby."
        ),
        "summary_network_protection_and_ads_disabled": (
            "Ochrana routeru proti malwaru a hrozbám je vypnutá, takže zařízením ve "
            "vaší síti nic nebrání v přístupu na známé škodlivé weby. Vypnuté je i "
            "blokování reklam."
        ),
        "summary_network_ddns_enabled": (
            "Na routeru je zapnuté dynamické DNS, takže vaši domácí síť lze z "
            "internetu najít pod stálým názvem, i když se změní její adresa. To se "
            "hodí pro vzdálený přístup, jinak je to zbytečné."
        ),
        "summary_zwave_inclusion_active": "Ovladač Z-Wave přidává nová zařízení.",
        "summary_zwave_inclusion_active_away": (
            "Ovladač Z-Wave přidává nová zařízení, zatímco nikdo není doma."
        ),
        "summary_zigbee_permit_join_open": (
            "Zigbee2MQTT přijímá nová zařízení (párování je zapnuté: {ids})."
        ),
        "summary_zigbee_permit_join_open_away": (
            "Zigbee2MQTT přijímá nová zařízení, zatímco nikdo není doma (párování je "
            "zapnuté: {ids})."
        ),
        "summary_addons_exposed_one": (
            "{count} doplněk naslouchá na portech hostitele a je dostupný komukoli "
            "ve vaší síti: {listed}."
        ),
        "summary_addons_exposed_few": (
            "{count} doplňky naslouchají na portech hostitele a jsou dostupné "
            "komukoli ve vaší síti: {listed}."
        ),
        "summary_addons_exposed_many": (
            "{count} doplňků naslouchá na portech hostitele a je dostupných komukoli "
            "ve vaší síti: {listed}."
        ),
        "summary_addons_unprotected_one": (
            "{count} doplněk běží s vypnutým režimem ochrany, což mu dává plný "
            "přístup k hostitelskému systému: {listed}."
        ),
        "summary_addons_unprotected_few": (
            "{count} doplňky běží s vypnutým režimem ochrany, což jim dává plný "
            "přístup k hostitelskému systému: {listed}."
        ),
        "summary_addons_unprotected_many": (
            "{count} doplňků běží s vypnutým režimem ochrany, což jim dává plný "
            "přístup k hostitelskému systému: {listed}."
        ),
        "summary_tokens_stale_one": (
            "{count} dlouhodobý přístupový token starší než {age}: {listed}. "
            "Home Assistant nepozná, zda se ještě používá; zvažte jeho výměnu."
        ),
        "summary_tokens_stale_few": (
            "{count} dlouhodobé přístupové tokeny starší než {age}: {listed}. "
            "Home Assistant nepozná, zda se ještě používají; zvažte jejich výměnu."
        ),
        "summary_tokens_stale_many": (
            "{count} dlouhodobých přístupových tokenů starších než {age}: "
            "{listed}. Home Assistant nepozná, zda se ještě používají; zvažte jejich "
            "výměnu."
        ),
        "summary_webhooks_public_one": (
            "{count} automatizace přijímá webhooky odkudkoli mimo místní síť: {listed}."
        ),
        "summary_webhooks_public_few": (
            "{count} automatizace přijímají webhooky odkudkoli mimo místní síť: "
            "{listed}."
        ),
        "summary_webhooks_public_many": (
            "{count} automatizací přijímá webhooky odkudkoli mimo místní síť: {listed}."
        ),
        "summary_router_updates_one": (
            "K dispozici je {count} aktualizace firmwaru routeru: {listed}."
        ),
        "summary_router_updates_few": (
            "K dispozici jsou {count} aktualizace firmwaru routeru: {listed}."
        ),
        "summary_router_updates_many": (
            "K dispozici je {count} aktualizací firmwaru routeru: {listed}."
        ),
        "summary_radio_updates_one": (
            "K dispozici je {count} aktualizace firmwaru rádiového koordinátoru nebo "
            "proxy: {listed}."
        ),
        "summary_radio_updates_few": (
            "K dispozici jsou {count} aktualizace firmwaru rádiového koordinátoru "
            "nebo proxy: {listed}."
        ),
        "summary_radio_updates_many": (
            "K dispozici je {count} aktualizací firmwaru rádiového koordinátoru nebo "
            "proxy: {listed}."
        ),
        "summary_discovered_devices_one": (
            "Home Assistant ve vaší síti objevil {count} nenastavené zařízení: "
            "{listed}."
        ),
        "summary_discovered_devices_few": (
            "Home Assistant ve vaší síti objevil {count} nenastavená zařízení: "
            "{listed}."
        ),
        "summary_discovered_devices_many": (
            "Home Assistant ve vaší síti objevil {count} nenastavených zařízení: "
            "{listed}."
        ),
        "summary_guest_clients_one": (
            "K síti Wi-Fi pro hosty je připojeno {count} zařízení, kterému jste "
            "nedůvěřovali, zatímco nikdo není doma: {listed}."
        ),
        "summary_guest_clients_few": (
            "K síti Wi-Fi pro hosty jsou připojena {count} zařízení, kterým jste "
            "nedůvěřovali, zatímco nikdo není doma: {listed}."
        ),
        "summary_guest_clients_many": (
            "K síti Wi-Fi pro hosty je připojeno {count} zařízení, kterým jste "
            "nedůvěřovali, zatímco nikdo není doma: {listed}."
        ),
        "summary_age_days_one": "{days} den",
        "summary_age_days_few": "{days} dny",
        "summary_age_days_many": "{days} dní",
        "summary_item_days": "{name} ({days} d)",
        "summary_webhook_critical_item": "{name} (může odemknout nebo otevřít vstup)",
        "summary_discovered_item": "{name} ({handler} přes {source})",
        "summary_and_more_one": "a {count} další",
        "summary_and_more_few": "a {count} další",
        "summary_and_more_many": "a {count} dalších",
        "summary_part_separator": "; ",
        "summary_sentence": "{text}.",
        "summary_new_admins_one": "nový účet správce: {listed}",
        "summary_new_admins_few": "nové účty správce: {listed}",
        "summary_new_admins_many": "nové účty správce: {listed}",
        "summary_new_tokens_one": "nový dlouhodobý přístupový token: {listed}",
        "summary_new_tokens_few": "nové dlouhodobé přístupové tokeny: {listed}",
        "summary_new_tokens_many": "nové dlouhodobé přístupové tokeny: {listed}",
        "summary_unknown_devices_plain_one": "Nové zařízení v síti: {listed}.",
        "summary_unknown_devices_plain_few": "Nová zařízení v síti: {listed}.",
        "summary_unknown_devices_plain_many": "Nová zařízení v síti: {listed}.",
        "summary_unknown_devices_away_one": (
            "Nové zařízení v síti, zatímco nikdo není doma: {listed}."
        ),
        "summary_unknown_devices_away_few": (
            "Nová zařízení v síti, zatímco nikdo není doma: {listed}."
        ),
        "summary_unknown_devices_away_many": (
            "Nová zařízení v síti, zatímco nikdo není doma: {listed}."
        ),
        "summary_unknown_devices_night_one": "Nové zařízení v síti v noci: {listed}.",
        "summary_unknown_devices_night_few": "Nová zařízení v síti v noci: {listed}.",
        "summary_unknown_devices_night_many": "Nová zařízení v síti v noci: {listed}.",
        "summary_radio_new_devices_plain_one": (
            "Připojilo se nové rádiové zařízení: {listed}."
        ),
        "summary_radio_new_devices_plain_few": (
            "Připojila se nová rádiová zařízení: {listed}."
        ),
        "summary_radio_new_devices_plain_many": (
            "Připojila se nová rádiová zařízení: {listed}."
        ),
        "summary_radio_new_devices_away_one": (
            "Připojilo se nové rádiové zařízení, zatímco nikdo není doma: {listed}."
        ),
        "summary_radio_new_devices_away_few": (
            "Připojila se nová rádiová zařízení, zatímco nikdo není doma: {listed}."
        ),
        "summary_radio_new_devices_away_many": (
            "Připojila se nová rádiová zařízení, zatímco nikdo není doma: {listed}."
        ),
        "summary_zwave_class_none": "bez zabezpečení",
        "summary_zwave_class_s0": "starší zabezpečení S0",
        "summary_zwave_class_item": "{name} ({label})",
        "summary_zwave_security_devices_one": (
            "bezpečnostní zařízení Z-Wave bez S2: {listed}"
        ),
        "summary_zwave_security_devices_few": (
            "bezpečnostní zařízení Z-Wave bez S2: {listed}"
        ),
        "summary_zwave_security_devices_many": (
            "bezpečnostní zařízení Z-Wave bez S2: {listed}"
        ),
        "summary_zwave_s0_devices_one": (
            "zařízení Z-Wave se starším zabezpečením S0: {listed}"
        ),
        "summary_zwave_s0_devices_few": (
            "zařízení Z-Wave se starším zabezpečením S0: {listed}"
        ),
        "summary_zwave_s0_devices_many": (
            "zařízení Z-Wave se starším zabezpečením S0: {listed}"
        ),
        "summary_upnp_router": "Váš router",
        "summary_upnp_router_named": "Váš router ({names})",
        "summary_upnp_how_ssdp": "ve vaší síti nabízí UPnP (Internet Gateway Device)",
        "summary_upnp_how_integration": "odpovídá integraci UPnP/IGD",
        "summary_upnp_how_discovery_flow": (
            "byl Home Assistantem rozpoznán jako brána UPnP"
        ),
        "summary_upnp_how_eero": "má v nastavení zapnuté UPnP",
        "summary_upnp_enabled": (
            "{subject} {how}. UPnP umožňuje zařízením ve vaší síti otevírat porty do "
            "internetu bez vašeho svolení, pokud to router neomezuje."
        ),
        "summary_upnp_enabled_with_mappings": "{sentence} {mappings}",
        "summary_upnp_open_mappings_one": (
            "Přes UPnP je teď otevřené {count} mapování portů."
        ),
        "summary_upnp_open_mappings_few": (
            "Přes UPnP jsou teď otevřená {count} mapování portů."
        ),
        "summary_upnp_open_mappings_many": (
            "Přes UPnP je teď otevřeno {count} mapování portů."
        ),
        "summary_upnp_added_one": (
            "Od poslední kontroly bylo přes UPnP otevřeno {count} nové mapování "
            "portů. Zařízení ve vaší síti požádalo router, aby ho zpřístupnil z "
            "internetu."
        ),
        "summary_upnp_added_few": (
            "Od poslední kontroly byla přes UPnP otevřena {count} nová mapování "
            "portů. Zařízení ve vaší síti požádalo router, aby ho zpřístupnil z "
            "internetu."
        ),
        "summary_upnp_added_many": (
            "Od poslední kontroly bylo přes UPnP otevřeno {count} nových mapování "
            "portů. Zařízení ve vaší síti požádalo router, aby ho zpřístupnil z "
            "internetu."
        ),
        "summary_upnp_added_total_one": (
            "Od poslední kontroly bylo přes UPnP otevřeno {count} nové mapování "
            "portů (celkem otevřeno: {total}). Zařízení ve vaší síti požádalo "
            "router, aby ho zpřístupnil z internetu."
        ),
        "summary_upnp_added_total_few": (
            "Od poslední kontroly byla přes UPnP otevřena {count} nová mapování "
            "portů (celkem otevřeno: {total}). Zařízení ve vaší síti požádalo "
            "router, aby ho zpřístupnil z internetu."
        ),
        "summary_upnp_added_total_many": (
            "Od poslední kontroly bylo přes UPnP otevřeno {count} nových mapování "
            "portů (celkem otevřeno: {total}). Zařízení ve vaší síti požádalo "
            "router, aby ho zpřístupnil z internetu."
        ),
        "summary_upnp_mappings_one": "{count} mapování",
        "summary_upnp_mappings_few": "{count} mapování",
        "summary_upnp_mappings_many": "{count} mapování",
        "summary_usage_upload_ratio": (
            "{name}: dnes zatím odesláno {current}, zhruba {times}krát víc než "
            "obvyklých {usual} do této hodiny."
        ),
        "summary_usage_upload_zero": (
            "{name}: dnes zatím odesláno {current}, přitom do této hodiny obvykle "
            "nepřenese nic."
        ),
        "summary_usage_download_ratio": (
            "{name}: dnes zatím staženo {current}, zhruba {times}krát víc než "
            "obvyklých {usual} do této hodiny."
        ),
        "summary_usage_download_zero": (
            "{name}: dnes zatím staženo {current}, přitom do této hodiny obvykle "
            "nepřenese nic."
        ),
        "summary_sensitive_exposed_one": (
            "{count} citlivá entita je zpřístupněna: {parts}.{holds}"
        ),
        "summary_sensitive_exposed_few": (
            "{count} citlivé entity jsou zpřístupněny: {parts}.{holds}"
        ),
        "summary_sensitive_exposed_many": (
            "{count} citlivých entit je zpřístupněno: {parts}.{holds}"
        ),
        "summary_sensitive_part_plain": "{ids} pro {assistant}",
        "summary_sensitive_part_no_pin": (
            "{ids} pro {assistant} bez PINu pro kritické akce"
        ),
        "summary_sensitive_part_outside_one": (
            "{ids} pro {assistant}, kde PIN pro kritické akce nepokrývá agenta "
            "pipeline {agents}"
        ),
        "summary_sensitive_part_outside_few": (
            "{ids} pro {assistant}, kde PIN pro kritické akce nepokrývá agenty "
            "pipeline {agents}"
        ),
        "summary_sensitive_part_outside_many": (
            "{ids} pro {assistant}, kde PIN pro kritické akce nepokrývá agenty "
            "pipeline {agents}"
        ),
        "summary_sensitive_part_unverified": (
            "{ids} pro {assistant}, kde nelze ověřit pokrytí PINem pro kritické akce"
        ),
        "summary_sensitive_group_holds": " {group} obsahuje {members}.",
        "summary_sensitive_relay_moves": " {relay} ovládá {members}.",
        "action_hint_high": "Naléhavé: zkontrolujte a zajistěte to hned.",
        "action_hint_medium": "Zkontrolujte brzy a zajistěte, pokud je to neobvyklé.",
        "action_hint_low": "Projděte si to, až budete mít čas.",
    },
    # Simplified Chinese (zh-Hans); _resolve_language maps HA's zh-Hans,
    # zh-CN and zh-SG here and leaves zh-Hant on English. Chinese has no
    # plural forms, so the one/few/many variants share one text.
    "zh": {
        "severity_title_high": "安全警报",
        "severity_title_medium": "家庭提醒",
        "severity_title_low": "家庭动态",
        "type_open_entry_while_away": "离家时有门窗开着",
        "type_open_entry_at_night": "夜间有门窗开着",
        "type_open_any_window_at_night_while_away": "夜间有窗户开着",
        "type_motion_detected_at_night_while_away": "离家时夜间检测到运动",
        "type_motion_detected_while_away": "离家时检测到运动",
        "type_unlocked_lock_at_night": "门锁未锁",
        "type_camera_entry_unsecured": "未关好的门窗附近有动静",
        "type_alarm_disarmed_during_external_threat": "警报解除时室外有动静",
        "type_appliance_power_duration": "电器功率持续时间",
        "type_appliance_away": "离家时{appliance}仍在运行",
        "type_plug_on_while_away": "离家时插座仍开着",
        "type_low_battery_sensors": "电池电量低",
        "type_entity_state_duration": "长时间未变化",
        "type_motion_detected_at_night_while_alarm_disarmed": (
            "夜间检测到运动，警报已解除"
        ),
        "type_unlabeled_rule": "Sentinel 提醒",
        "type_ha_sensitive_entity_exposed_without_pin": (
            "敏感实体在没有 PIN 的情况下被公开"
        ),
        "type_ha_new_admin_or_token": "新的管理员或访问令牌",
        "type_ha_long_lived_token_stale": "过旧的长期访问令牌",
        "type_ha_failed_logins": "登录尝试失败",
        "type_ha_cloud_remote_ui_enabled": "已启用云端远程访问",
        "type_ha_addon_exposed_port": "加载项端口暴露在主机上",
        "type_ha_addon_unprotected": "加载项保护模式已关闭",
        "type_ha_webhook_automation_public": "公开的 Webhook 自动化",
        "type_ha_trusted_networks_bypass_login": "受信任网络可绕过登录",
        "type_ha_http_proxy_misconfigured": "IP 封禁已禁用",
        "type_security_device_unavailable": "安全设备不可用",
        "type_network_unconfigured_discovered_device": "发现未配置的设备",
        "type_network_router_update_pending": "路由器有可用更新",
        "type_network_upnp_enabled": "路由器已启用 UPnP",
        "type_network_public_ip_changed": "公网 IP 地址已变化",
        "type_network_upnp_port_mapping_added": "新的 UPnP 端口映射",
        "type_radio_new_device_joined": "有新的无线设备加入",
        "type_network_unknown_device_joined": "网络中出现新设备",
        "type_network_guest_client_present": "访客 Wi-Fi 上有不受信任的设备",
        "type_network_client_usage_anomaly": "某设备的数据流量远超平常",
        "type_network_client_present_when": "某设备在不该出现的时候在网络上",
        "type_network_client_absent_when": "某设备不在网络上",
        "type_network_posture_equals": "某项路由器设置处于你关注的值",
        "type_network_guest_network_idle": "访客 Wi-Fi 开着但没人用",
        "type_network_wpa3_disabled": "WPA3 已关闭",
        "type_network_protection_disabled": "路由器威胁拦截已关闭",
        "type_network_ddns_enabled": "动态 DNS 已开启",
        "type_zwave_insecure_security_class": "Z-Wave 设备没有 S2 安全",
        "type_zigbee_permit_join_open": "Zigbee 配对已开放",
        "type_zwave_inclusion_active": "Z-Wave 控制器正处于配对状态",
        "type_radio_coordinator_update_pending": "无线协调器有可用更新",
        "type_alarm_state_mismatch": "警报状态不一致",
        "type_alarm_disarmed_open_entry": "门窗开着，警报已解除",
        "type_baseline_deviation": "数值异常",
        "type_time_of_day_anomaly": "在这个时段不寻常",
        "type_entity_staleness": "数据没有更新",
        "type_lambda": "自定义规则提醒",
        "type_motion_while_alarm_disarmed_and_home_present": (
            "检测到运动，警报已解除，有人在家"
        ),
        "type_motion_without_camera_activity": "检测到运动但摄像头无动静",
        "type_multiple_entries_open_count": "多个门窗开着",
        "type_open_entry_when_home": "在家时有门窗开着",
        "type_sensor_threshold_condition": "传感器超过阈值",
        "type_sensor_threshold_condition_below": "传感器低于阈值",
        "type_unavailable_sensors": "传感器不可用",
        "type_unavailable_sensors_while_home": "在家时传感器不可用",
        "type_unknown_person_camera_no_home": "离家时摄像头拍到陌生人",
        "type_unknown_person_camera_when_home": "在家时摄像头拍到陌生人",
        "type_pet_detected_at_night_no_occupancy": "离家时夜间摄像头拍到宠物",
        "type_unlocked_lock_when_home": "在家时门锁未锁",
        "type_unlocked_lock_while_away": "离家时门锁未锁",
        "subtitle_appliance_finished": "{appliance}已完成",
        "subtitle_appliance_cycle_complete": "电器运行周期已完成",
        "subtitle_entry_open_alarm_disarmed": "{entry_name}开着，警报已解除",
        "subtitle_power_deviation": "{appliance}：功率比预期{direction}",
        "subtitle_reading_deviation": "{appliance}：读数比预期{direction}",
        "subtitle_entry_open": "{entity}开着",
        "subtitle_motion_night_alarm_disarmed": "{sensor}：夜间检测到运动，警报已解除",
        "subtitle_motion_alarm_disarmed_home": (
            "{sensor}：检测到运动，警报已解除，有人在家"
        ),
        "subtitle_motion_no_camera": "{sensor}：检测到运动，摄像头无活动",
        "subtitle_motion_night_away": "{sensor}：离家时夜间检测到运动",
        "subtitle_motion_away": "{sensor}：离家时检测到运动",
        "subtitle_state_open_for": "{entity}已开着 {duration}",
        "subtitle_state_unlocked_for": "{entity}已未锁 {duration}",
        "subtitle_state_unchanged_for": "{entity}已 {duration} 未变化",
        "duration_hours_short": "{hours} 小时",
        "duration_minutes_short": "{minutes} 分钟",
        "direction_lower": "低",
        "direction_higher": "高",
        "fallback_entry": "门窗",
        "fallback_sensor": "传感器",
        "fallback_unknown_entity": "未知实体",
        "fallback_message": "{summary}：{entity}。{action_hint}",
        "persistent_fallback": (
            "{summary}（严重级别：{severity}），涉及 {entities}。{hint}"
        ),
        "batch_title": "家庭动态",
        "batch_message": "{count} 条家庭动态：{type_summary}。",
        "batch_more": "…以及另外 {count} 条",
        "also_line": "另外：{names}",
        "also_unknown_person": "{camera} 检测到陌生人",
        "also_unknown_person_any": "摄像头检测到陌生人",
        "canary_would_run": "试运行：Sentinel 本会对 {targets} 执行 {actions}。",
        "action_ran": "Sentinel 已对 {targets} 执行 {actions}。",
        "action_tried": "Sentinel 尝试对 {targets} 执行 {actions}，可能未成功。",
        "action_unconfirmed": (
            "Sentinel 已对 {targets} 执行 {actions}，但状态未见变化。"
        ),
        "undo_done": "已重新打开：{targets}。",
        "undo_failed": "无法重新打开：{targets}。",
        "undo_refused": "此提醒已无法撤销。",
        "undo_nothing": "无可撤销：Sentinel 关闭的设备已重新打开，或之后被人切换过。",
        "execute_done": "已完成：对 {targets} 执行 {actions}。",
        "execute_unconfirmed": "已对 {targets} 执行 {actions}，但状态未见变化。",
        "execute_failed": "对 {targets} 执行 {actions} 可能未成功。",
        "execute_needs_you": (
            "未从提醒执行：对 {targets} 执行 {actions} 需要您本人操作。"
            "请询问助手，或在 Home Assistant 中操作。"
        ),
        "execute_unavailable": "未执行：{targets} 当前无法连接。",
        "execute_no_longer_due": (
            "未执行：已有人在家或行程已结束，{targets} 可保持原状。"
        ),
        "execute_not_run": (
            "未执行：对 {targets} 执行 {actions}。"
            "如仍需要，请在 Home Assistant 中操作。"
        ),
        "execute_presence_unknown": (
            "未执行：Sentinel 无法确定是否所有人仍不在家。"
            "如需关闭 {targets}，请在 Home Assistant 中操作。"
        ),
        "line_away": "{targets}（所有人已离家 {minutes} 分钟）",
        "also_more": "另有 {count} 个",
        "condition_open_while_away": "离家时开着",
        "condition_open_while_home": "在家时开着",
        "condition_open_at_night": "夜间开着",
        "condition_alarm_disarmed": "警报已解除",
        "condition_open_too_long": "开着太久",
        "condition_unlocked_too_long": "未锁太久",
        "digest_title": "Sentinel 每日摘要",
        "digest_message": (
            "Sentinel：过去 24 小时共有 {count} 条提醒（{sev_summary}）。"
        ),
        "audit_report_title": "安全审计报告",
        "trust_several": "认识的设备可以用 Sentinel 的信任设备服务标记为可信。",
        "audit_report_not_run": "未能运行的检查",
        "audit_report_notes": "备注",
        "audit_report_other": "其他",
        "audit_report_truncated": "已截断；其余内容请运行 run_network_audit 服务查看。",
        "severity_word_high": "高",
        "severity_word_medium": "中",
        "severity_word_low": "低",
        "action_confirm": "确认",
        "action_cancel": "取消",
        "action_trust_device": "信任设备",
        "action_ask_agent": "询问助手",
        "action_arm_alarm": "布防",
        "action_execute": "执行",
        "action_undo": "撤销",
        "action_false_alarm": "误报",
        "action_snooze_24h": "24 小时内不提醒",
        "action_snooze_always": "不再提醒",
        "type_camera_missing_snapshot_night_home": "在家时夜间摄像头无快照",
        "type_phone_battery_low_at_night_home": "在家时夜间手机电量低",
        "type_vehicle_detected_near_camera_home": "在家时摄像头拍到车辆",
        "type_unknown_person_camera_night_home": "在家时夜间摄像头拍到陌生人",
        "snooze_confirm_title": "确认不再提醒",
        "snooze_confirm_message": "以后不再提醒“{friendly}”？之后只能在设置中撤销。",
        "body_a_camera": "一个摄像头",
        "body_an_entry": "一处门窗",
        "body_appliance_power": (
            "{appliance}{duration}功率{power}，{threshold}。请检查。"
        ),
        "body_plug_on_while_away": "{plugs}仍开着，所有人已离家至少 {minutes} 分钟。",
        "body_plugs_on_while_away": "{plugs}仍开着，所有人已离家至少 {minutes} 分钟。",
        "body_appliance_away": "{appliance}功率{power}，家中无人。",
        "body_power_watts": "约 {watts} W",
        "body_power_unknown": "较高",
        "body_duration_min": "持续 {minutes} 分钟",
        "body_duration_unknown": "长时间",
        "body_threshold_min": "超过 {minutes} 分钟的阈值",
        "body_threshold_unknown": "超过设定的阈值",
        "body_alarm_camera_seen_ago": "{camera}在 {minutes} 分钟前拍到一个未识别的人。",
        "body_alarm_camera_seen": "{camera}拍到一个未识别的人。",
        "body_pet_seen_ago": (
            "{camera}在 {minutes} 分钟前拍到{animal}。在家状态显示无人在家。"
        ),
        "body_pet_seen": "{camera}拍到{animal}。在家状态显示无人在家。",
        "animal_cat": "猫",
        "animal_kitten": "小猫",
        "animal_kitty": "小猫",
        "animal_dog": "狗",
        "animal_puppy": "小狗",
        "animal_rabbit": "兔子",
        "animal_bunny": "小兔",
        "animal_hamster": "仓鼠",
        "animal_bird": "鸟",
        "animal_parrot": "鹦鹉",
        "animal_pet": "宠物",
        "body_alarm_disarmed_since": "警报自 {since} 起处于解除状态。",
        "body_alarm_disarmed_now": "警报当前处于解除状态。",
        "body_alarm_cta": "请布防警报或查看摄像头。",
        "body_entry_alarm_since": "警报自 {since} 起已解除。",
        "body_entry_alarm_now": "警报已解除。",
        "body_entry_open_alarm": (
            "{entry}开着。{alarm}请把它关上；如果是预期内的，可以暂停提醒。"
        ),
        "disarm_since_other_day": "{date} {time}",
        "body_baseline_values": (
            "{appliance}：当前 {cur}{unit}，平时 {base}{unit}{pct}。{cta}"
        ),
        "body_baseline_pct_above": "（比正常高 {pct}%）",
        "body_baseline_pct_below": "（比正常低 {pct}%）",
        "body_baseline_noval": "{appliance}的{noun}{direction}正常水平。{cta}",
        "body_baseline_noval_pct": (
            "{appliance}的{noun}{direction}正常水平 {pct}%。{cta}"
        ),
        "body_dir_above": "高于",
        "body_dir_below": "低于",
        "body_noun_power": "功率",
        "body_noun_reading": "读数",
        "body_cta_appliance": "请检查电器。",
        "body_cta_worth": "值得检查一下。",
        "body_appliance_power_explained": (
            "{appliance}{duration}功率{power}，{threshold}。{note}"
        ),
        "body_hvac_expected": "可能是{demand}所致{outdoor}。",
        "hvac_demand_heating": "供暖",
        "hvac_demand_cooling": "制冷",
        "hvac_demand_heating_and_cooling": "供暖和制冷",
        "hvac_outdoor": "，室外 {temp}",
        "body_stale_person": (
            "{name}的位置追踪已经{age}没有更新。请检查其手机是否开机并能连上网络。"
        ),
        "body_stale_sensor": "{name}的数据已经{age}没有更新。请检查传感器。",
        "age_unknown": "很长时间",
        "age_day_one": "约 1 天",
        "age_days_few": "约 {count} 天",
        "age_days_many": "约 {count} 天",
        "age_hour_one": "约 1 小时",
        "age_hours_few": "约 {count} 小时",
        "age_hours_many": "约 {count} 小时",
        "summary_device_minutes": "{name}（{minutes} 分钟）",
        "summary_security_devices_one": (
            "{count} 个安全设备不可用已超过 {minutes} 分钟：{listed}。"
        ),
        "summary_security_devices_few": (
            "{count} 个安全设备不可用已超过 {minutes} 分钟：{listed}。"
        ),
        "summary_security_devices_many": (
            "{count} 个安全设备不可用已超过 {minutes} 分钟：{listed}。"
        ),
        "summary_ha_cloud_remote_ui_enabled": (
            "Home Assistant Cloud 远程访问已开启，因此可以从互联网访问此实例。"
        ),
        "summary_ha_failed_logins": (
            "Home Assistant 记录到登录失败；来源地址请查看“Login attempt failed”通知。"
        ),
        "summary_ha_trusted_networks_bypass_login": (
            "trusted_networks 认证提供方允许跳过登录：受信任网络上的任何设备无需密码"
            "即可登录。"
        ),
        "summary_ha_ip_ban_disabled": (
            "登录失败后的 IP 封禁已关闭，因此反复猜测密码永远不会被阻止。"
        ),
        "summary_ha_no_login_threshold": (
            "未配置登录尝试次数阈值，因此登录失败后 IP 封禁永远不会触发。"
        ),
        "summary_network_public_ip_changed": (
            "自上次检查以来，您家的公网 IP 地址已变更。依赖旧地址的远程访问（动态 DNS"
            "、VPN 端点、通过 IP "
            "访问的端口转发）在更新之前可能无法使用。"
        ),
        "summary_network_guest_network_idle_one": (
            "您的访客 Wi-Fi 网络已开启，已有 {days} 天没有访客连接。没人使用的网络只"
            "是多了一条进入的途径。"
        ),
        "summary_network_guest_network_idle_few": (
            "您的访客 Wi-Fi 网络已开启，已有 {days} 天没有访客连接。没人使用的网络只"
            "是多了一条进入的途径。"
        ),
        "summary_network_guest_network_idle_many": (
            "您的访客 Wi-Fi 网络已开启，已有 {days} 天没有访客连接。没人使用的网络只"
            "是多了一条进入的途径。"
        ),
        "summary_network_wpa3_disabled": (
            "您的 Wi-Fi 网络已关闭 WPA3，设备会使用较旧的 WPA2 保护连接。WPA3 更能抵"
            "御密码猜测。"
        ),
        "summary_network_protection_disabled": (
            "路由器的恶意软件与威胁拦截已关闭，网络中的设备访问已知恶意网站时不会"
            "被阻止。"
        ),
        "summary_network_protection_and_ads_disabled": (
            "路由器的恶意软件与威胁拦截已关闭，网络中的设备访问已知恶意网站时不会被阻"
            "止。广告拦截也已"
            "关闭。"
        ),
        "summary_network_ddns_enabled": (
            "路由器已开启动态 DNS，即使地址变化，也能通过固定名称从互联网找到您的家庭"
            "网络。这对远程访问有用，否则没有必要。"
        ),
        "summary_zwave_inclusion_active": "Z-Wave 控制器正在添加新设备。",
        "summary_zwave_inclusion_active_away": (
            "无人在家时，Z-Wave 控制器正在添加新设备。"
        ),
        "summary_zigbee_permit_join_open": (
            "Zigbee2MQTT 正在接受新设备（允许加入已开启：{ids}）。"
        ),
        "summary_zigbee_permit_join_open_away": (
            "无人在家时，Zigbee2MQTT 正在接受新设备（允许加入已开启：{ids}）。"
        ),
        "summary_addons_exposed_one": (
            "{count} 个加载项在主机端口上监听，网络中的任何设备都能访问：{listed}。"
        ),
        "summary_addons_exposed_few": (
            "{count} 个加载项在主机端口上监听，网络中的任何设备都能访问：{listed}。"
        ),
        "summary_addons_exposed_many": (
            "{count} 个加载项在主机端口上监听，网络中的任何设备都能访问：{listed}。"
        ),
        "summary_addons_unprotected_one": (
            "{count} 个加载项在关闭保护模式的情况下运行，可完全访问主机系统：{listed}。"
        ),
        "summary_addons_unprotected_few": (
            "{count} 个加载项在关闭保护模式的情况下运行，可完全访问主机系统：{listed}。"
        ),
        "summary_addons_unprotected_many": (
            "{count} 个加载项在关闭保护模式的情况下运行，可完全访问主机系统：{listed}。"
        ),
        "summary_tokens_stale_one": (
            "{count} 个长期访问令牌已超过 {age}：{listed}。Home Assistant "
            "无法判断它们是否仍在使用；建议更换。"
        ),
        "summary_tokens_stale_few": (
            "{count} 个长期访问令牌已超过 {age}：{listed}。Home Assistant "
            "无法判断它们是否仍在使用；建议更换。"
        ),
        "summary_tokens_stale_many": (
            "{count} 个长期访问令牌已超过 {age}：{listed}。Home Assistant "
            "无法判断它们是否仍在使用；建议更换。"
        ),
        "summary_webhooks_public_one": (
            "{count} 个自动化接受来自本地网络之外的 webhook：{listed}。"
        ),
        "summary_webhooks_public_few": (
            "{count} 个自动化接受来自本地网络之外的 webhook：{listed}。"
        ),
        "summary_webhooks_public_many": (
            "{count} 个自动化接受来自本地网络之外的 webhook：{listed}。"
        ),
        "summary_router_updates_one": "路由器固件有 {count} 个可用更新：{listed}。",
        "summary_router_updates_few": "路由器固件有 {count} 个可用更新：{listed}。",
        "summary_router_updates_many": "路由器固件有 {count} 个可用更新：{listed}。",
        "summary_radio_updates_one": (
            "无线协调器或代理固件有 {count} 个可用更新：{listed}。"
        ),
        "summary_radio_updates_few": (
            "无线协调器或代理固件有 {count} 个可用更新：{listed}。"
        ),
        "summary_radio_updates_many": (
            "无线协调器或代理固件有 {count} 个可用更新：{listed}。"
        ),
        "summary_discovered_devices_one": (
            "Home Assistant 在您的网络中发现了 {count} 个未配置的设备：{listed}。"
        ),
        "summary_discovered_devices_few": (
            "Home Assistant 在您的网络中发现了 {count} 个未配置的设备：{listed}。"
        ),
        "summary_discovered_devices_many": (
            "Home Assistant 在您的网络中发现了 {count} 个未配置的设备：{listed}。"
        ),
        "summary_guest_clients_one": (
            "无人在家时，访客 Wi-Fi 上连接了 {count} 台您未信任的设备：{listed}。"
        ),
        "summary_guest_clients_few": (
            "无人在家时，访客 Wi-Fi 上连接了 {count} 台您未信任的设备：{listed}。"
        ),
        "summary_guest_clients_many": (
            "无人在家时，访客 Wi-Fi 上连接了 {count} 台您未信任的设备：{listed}。"
        ),
        "summary_age_days_one": "{days} 天",
        "summary_age_days_few": "{days} 天",
        "summary_age_days_many": "{days} 天",
        "summary_item_days": "{name}（{days} 天）",
        "summary_webhook_critical_item": "{name}（可解锁或打开出入口）",
        "summary_discovered_item": "{name}（{handler}，经由 {source}）",
        "summary_and_more_one": "另外 {count} 个",
        "summary_and_more_few": "另外 {count} 个",
        "summary_and_more_many": "另外 {count} 个",
        "summary_part_separator": "；",
        "summary_sentence": "{text}。",
        "summary_new_admins_one": "新的管理员账户：{listed}",
        "summary_new_admins_few": "新的管理员账户：{listed}",
        "summary_new_admins_many": "新的管理员账户：{listed}",
        "summary_new_tokens_one": "新的长期访问令牌：{listed}",
        "summary_new_tokens_few": "新的长期访问令牌：{listed}",
        "summary_new_tokens_many": "新的长期访问令牌：{listed}",
        "summary_unknown_devices_plain_one": "网络中出现新设备：{listed}。",
        "summary_unknown_devices_plain_few": "网络中出现新设备：{listed}。",
        "summary_unknown_devices_plain_many": "网络中出现新设备：{listed}。",
        "summary_unknown_devices_away_one": "无人在家时网络中出现新设备：{listed}。",
        "summary_unknown_devices_away_few": "无人在家时网络中出现新设备：{listed}。",
        "summary_unknown_devices_away_many": "无人在家时网络中出现新设备：{listed}。",
        "summary_unknown_devices_night_one": "夜间网络中出现新设备：{listed}。",
        "summary_unknown_devices_night_few": "夜间网络中出现新设备：{listed}。",
        "summary_unknown_devices_night_many": "夜间网络中出现新设备：{listed}。",
        "summary_radio_new_devices_plain_one": "有新的无线设备加入：{listed}。",
        "summary_radio_new_devices_plain_few": "有新的无线设备加入：{listed}。",
        "summary_radio_new_devices_plain_many": "有新的无线设备加入：{listed}。",
        "summary_radio_new_devices_away_one": (
            "无人在家时有新的无线设备加入：{listed}。"
        ),
        "summary_radio_new_devices_away_few": (
            "无人在家时有新的无线设备加入：{listed}。"
        ),
        "summary_radio_new_devices_away_many": (
            "无人在家时有新的无线设备加入：{listed}。"
        ),
        "summary_zwave_class_none": "无安全加密",
        "summary_zwave_class_s0": "旧版 S0 安全",
        "summary_zwave_class_item": "{name}（{label}）",
        "summary_zwave_security_devices_one": "未使用 S2 的 Z-Wave 安全设备：{listed}",
        "summary_zwave_security_devices_few": "未使用 S2 的 Z-Wave 安全设备：{listed}",
        "summary_zwave_security_devices_many": "未使用 S2 的 Z-Wave 安全设备：{listed}",
        "summary_zwave_s0_devices_one": "使用旧版 S0 安全的 Z-Wave 设备：{listed}",
        "summary_zwave_s0_devices_few": "使用旧版 S0 安全的 Z-Wave 设备：{listed}",
        "summary_zwave_s0_devices_many": "使用旧版 S0 安全的 Z-Wave 设备：{listed}",
        "summary_upnp_router": "您的路由器",
        "summary_upnp_router_named": "您的路由器（{names}）",
        "summary_upnp_how_ssdp": "正在您的网络上广播 UPnP（Internet Gateway Device）",
        "summary_upnp_how_integration": "正在响应 UPnP/IGD 集成",
        "summary_upnp_how_discovery_flow": "被 Home Assistant 发现为 UPnP 网关",
        "summary_upnp_how_eero": "在设置中开启了 UPnP",
        "summary_upnp_enabled": (
            "{subject}{how}。UPnP "
            "允许您网络中的设备在未经您同意的情况下向互联网开放端口，除非路由器加以限"
            "制。"
        ),
        "summary_upnp_enabled_with_mappings": "{sentence}{mappings}",
        "summary_upnp_open_mappings_one": "目前有 {count} 个端口映射通过 UPnP 打开。",
        "summary_upnp_open_mappings_few": "目前有 {count} 个端口映射通过 UPnP 打开。",
        "summary_upnp_open_mappings_many": "目前有 {count} 个端口映射通过 UPnP 打开。",
        "summary_upnp_added_one": (
            "自上次检查以来，有 {count} 个新的端口映射通过 UPnP "
            "打开。您网络中的某台设备请求路由器使其可从互联网访问。"
        ),
        "summary_upnp_added_few": (
            "自上次检查以来，有 {count} 个新的端口映射通过 UPnP "
            "打开。您网络中的某台设备请求路由器使其可从互联网访问。"
        ),
        "summary_upnp_added_many": (
            "自上次检查以来，有 {count} 个新的端口映射通过 UPnP "
            "打开。您网络中的某台设备请求路由器使其可从互联网访问。"
        ),
        "summary_upnp_added_total_one": (
            "自上次检查以来，有 {count} 个新的端口映射通过 UPnP 打开（共 {total}"
            "处于打开状态）。您网络中的某台设备请求路由器使其可从互联网访问。"
        ),
        "summary_upnp_added_total_few": (
            "自上次检查以来，有 {count} 个新的端口映射通过 UPnP 打开（共 {total}"
            "处于打开状态）。您网络中的某台设备请求路由器使其可从互联网访问。"
        ),
        "summary_upnp_added_total_many": (
            "自上次检查以来，有 {count} 个新的端口映射通过 UPnP 打开（共 {total}"
            "处于打开状态）。您网络中的某台设备请求路由器使其可从互联网访问。"
        ),
        "summary_upnp_mappings_one": "{count} 个映射",
        "summary_upnp_mappings_few": "{count} 个映射",
        "summary_upnp_mappings_many": "{count} 个映射",
        "summary_usage_upload_ratio": (
            "{name} 今天到目前为止已上传 {current}，约为此时段通常 {usual} 的 "
            "{times} 倍。"
        ),
        "summary_usage_upload_zero": (
            "{name} 今天到目前为止已上传 {current}，而通常到这个时间它没有任何流量。"
        ),
        "summary_usage_download_ratio": (
            "{name} 今天到目前为止已下载 {current}，约为此时段通常 {usual} 的 "
            "{times} 倍。"
        ),
        "summary_usage_download_zero": (
            "{name} 今天到目前为止已下载 {current}，而通常到这个时间它没有任何流量。"
        ),
        "summary_sensitive_exposed_one": "{count} 个敏感实体已暴露：{parts}。{holds}",
        "summary_sensitive_exposed_few": "{count} 个敏感实体已暴露：{parts}。{holds}",
        "summary_sensitive_exposed_many": "{count} 个敏感实体已暴露：{parts}。{holds}",
        "summary_sensitive_part_plain": "{ids} 暴露给 {assistant}",
        "summary_sensitive_part_no_pin": (
            "{ids} 暴露给 {assistant}，且未启用关键操作 PIN"
        ),
        "summary_sensitive_part_outside_one": (
            "{ids} 暴露给 {assistant}，而关键操作 PIN 未覆盖管道代理 {agents}"
        ),
        "summary_sensitive_part_outside_few": (
            "{ids} 暴露给 {assistant}，而关键操作 PIN 未覆盖管道代理 {agents}"
        ),
        "summary_sensitive_part_outside_many": (
            "{ids} 暴露给 {assistant}，而关键操作 PIN 未覆盖管道代理 {agents}"
        ),
        "summary_sensitive_part_unverified": (
            "{ids} 暴露给 {assistant}，且无法确认关键操作 PIN 的覆盖范围"
        ),
        "summary_sensitive_group_holds": "{group} 包含 {members}。",
        "summary_sensitive_relay_moves": "{relay} 控制 {members}。",
        "action_hint_high": "紧急：请立即检查并确保安全。",
        "action_hint_medium": "请尽快检查；如果不是预期内的，请确保安全。",
        "action_hint_low": "方便时查看一下。",
    },
}

_DEFAULT_LANGUAGE = "en"
# HA names Chinese by script (zh-Hans, zh-Hant); only Simplified has a
# table, so Traditional must not fall into it by its base language.
_ZH_HANS_PREFIXES = ("zh-hans", "zh-cn", "zh-sg")


def _resolve_language(hass: HomeAssistant | None) -> str:
    """Resolve the message language from the HA instance's configured language."""
    if hass is None:
        return _DEFAULT_LANGUAGE
    # Guard the config attribute itself, not just language: notification
    # dispatch must never crash on language resolution, and lightweight
    # test doubles may not carry a config object at all.
    config = getattr(hass, "config", None)
    language = getattr(config, "language", None) or _DEFAULT_LANGUAGE
    code = language.lower()
    base = code.split("-", 1)[0]
    if base == "zh":
        simplified = code == "zh" or code.startswith(_ZH_HANS_PREFIXES)
        return "zh" if simplified else _DEFAULT_LANGUAGE
    return base if base in _MESSAGES else _DEFAULT_LANGUAGE


def notif_msg(hass: HomeAssistant | None, key: str, /, **kwargs: Any) -> str:
    """
    Return the localized Sentinel notification-chrome string for ``key``.

    Falls back to the English string if the resolved language is
    missing the key, and to the key itself if English is missing it
    too (so a bug here shows up as an odd sentence, not a crash).
    That promise also covers formatting: this runs on the last hop of
    the notification pipeline, so a template whose placeholders drift
    from what the call site supplies degrades to the English (then
    unformatted) string instead of raising and losing the alert.
    """
    language = _resolve_language(hass)
    table = _MESSAGES.get(language, _MESSAGES[_DEFAULT_LANGUAGE])
    english = _MESSAGES[_DEFAULT_LANGUAGE].get(key)
    template = table.get(key) or english
    if template is None:
        # Unknown message id: return it verbatim and never treat it as a
        # format template — the id may be data-derived (e.g. a stored
        # severity word in the daily digest).
        return key
    if not kwargs:
        return template
    for candidate in (template, english):
        if candidate is None:
            continue
        try:
            return candidate.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            continue
    return template


def notif_language(hass: HomeAssistant | None) -> str:
    """Return the resolved notification language (``"en"`` when unsupported)."""
    return _resolve_language(hass)


def notif_plural_category(count: int) -> str:
    """
    Return ``"one"``, ``"few"`` or ``"many"`` for a whole-number *count*.

    1 is "one"; numbers ending in 2-4 are "few" except 12-14; everything
    else is "many". For 22-24, 32-34, ... this picks the form Czech uses
    after a spoken "dvacet dva" ("22 dny"); "dvaadvacet dní" is the other
    accepted form. English tables give ``few`` and ``many`` the same text,
    so the same call site serves both languages.
    """
    n = abs(int(count))
    if n == 1:
        return "one"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:  # noqa: PLR2004
        return "few"
    return "many"
