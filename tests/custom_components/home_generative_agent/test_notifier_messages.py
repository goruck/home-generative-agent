# ruff: noqa: S101
"""Tests for the localized Sentinel notification-chrome messages."""

import re
from pathlib import Path
from string import Formatter
from types import SimpleNamespace
from typing import Any

import pytest

from custom_components.home_generative_agent.sentinel.notifier import (
    _KNOWN_TYPE_LABEL_KEYS,
)
from custom_components.home_generative_agent.sentinel.notifier_messages import (
    _DEFAULT_LANGUAGE,
    _MESSAGES,
    notif_language,
    notif_msg,
    notif_plural_category,
)

# One dummy value per placeholder name used anywhere in the tables. A KeyError
# in test_templates_format_cleanly means a language introduced a placeholder
# without adding it here (and without it existing in the English template).
_DUMMY_KWARGS: dict[str, Any] = {
    "appliance": "Washer",
    "plugs": "Drier",
    "note": "Likely from heating, 2 °C outside.",
    "demand": "heating",
    "outdoor": ", 2 °C outside",
    "temp": "2 °C",
    "entry_name": "Front Door",
    "direction": "higher",
    "summary": "Motion while away",
    "entity": "Front Door",
    "sensor": "Backyard",
    "entities": "Front Door, Back Door",
    "names": "Kitchen Window, Landing Window",
    "action_hint": "Review when convenient.",
    "hint": "Review when convenient.",
    "severity": "high",
    "count": 2,
    "plural": "s",
    "type_summary": "Motion while away",
    "sev_summary": "2 high",
    "friendly": "Motion while away",
    "duration": "3 h",
    "hours": 3,
    "minutes": 30,
    "actions": "lock.lock",
    "targets": "Front Door",
    "power": "about 5 W",
    "watts": 5,
    "threshold": "above the 60 min threshold",
    "camera": "Front Camera",
    "animal": "cat",
    "since": "8:30",
    "entry": "Front Door",
    "alarm": "Alarm disarmed.",
    "date": "18. 10.",
    "time": "7:05",
    "cur": 1.5,
    "unit": "W",
    "base": 1.0,
    "pct": 5,
    "cta": "Check appliance.",
    "noun": "power",
    "name": "Washer",
    "age": "about 3 days",
    "listed": "Camera (30 min)",
    "days": 3,
    "ids": "switch.z2m_bridge_permit_join",
    "handler": "hue",
    "source": "zeroconf",
    "text": "New administrator account: alice",
    "parts": "lock.front_door to Alexa",
    "holds": "",
    "group": "cover.all_covers",
    "relay": "switch.garage_relay",
    "members": "cover.garage_door",
    "agents": "conversation.home_assistant",
    "assistant": "Alexa",
    "label": "no security",
    "subject": "Your router",
    "how": "has UPnP turned on in its settings",
    "sentence": "Your router has UPnP on.",
    "mappings": "3 port mappings are currently open through UPnP.",
    "total": "3 mappings",
    "current": "3.2 GB",
    "usual": "800 MB",
    "times": "4.0",
}


def _fake_hass(language: str) -> Any:
    return SimpleNamespace(config=SimpleNamespace(language=language))


def _placeholders(template: str) -> set[str]:
    return {name for _, name, _, _ in Formatter().parse(template) if name}


def test_default_language_is_english():
    assert _DEFAULT_LANGUAGE == "en"
    assert _DEFAULT_LANGUAGE in _MESSAGES


def test_every_language_has_exactly_the_english_key_set():
    """A key present in only one language silently degrades to the raw key."""
    english_keys = set(_MESSAGES[_DEFAULT_LANGUAGE])
    for language, table in _MESSAGES.items():
        assert set(table) == english_keys, (
            f"language {language!r} keys diverge from English"
        )


def test_placeholders_are_subset_of_english_per_key():
    """
    Translations may drop placeholders but never add them.

    Czech pluralization legitimately ignores the English ``{plural}``
    suffix, but a placeholder the call site does not supply would
    KeyError at notification time.
    """
    for language, table in _MESSAGES.items():
        for key, template in table.items():
            allowed = _placeholders(_MESSAGES[_DEFAULT_LANGUAGE][key])
            assert _placeholders(template) <= allowed, (language, key)


def test_templates_format_cleanly():
    """Malformed braces or unknown placeholders raise at format time."""
    for table in _MESSAGES.values():
        for template in table.values():
            needed = _placeholders(template)
            formatted = template.format(**{k: _DUMMY_KWARGS[k] for k in needed})
            assert "{" not in formatted


def test_known_type_label_keys_all_resolve_to_english_strings():
    """
    Every type-label key must exist in the English message table.

    Otherwise notifications would show raw message ids like
    ``type_appliance_power_duration`` (the #537 pitfall class).
    """
    english = _MESSAGES[_DEFAULT_LANGUAGE]
    for anomaly_type, message_key in _KNOWN_TYPE_LABEL_KEYS.items():
        assert message_key in english, (anomaly_type, message_key)


def test_none_hass_falls_back_to_english():
    assert notif_msg(None, "severity_title_high") == "Security Alert"


def test_hass_without_config_falls_back_to_english():
    """Minimal test doubles (and any odd runtime state) must not crash."""
    bare: Any = SimpleNamespace()
    assert notif_msg(bare, "severity_title_high") == "Security Alert"


def test_unsupported_language_falls_back_to_english():
    hass = _fake_hass("de")
    assert notif_msg(hass, "severity_title_high") == "Security Alert"


def test_czech_language_resolves_czech_string():
    hass = _fake_hass("cs")
    assert notif_msg(hass, "severity_title_high") == "Bezpečnostní výstraha"


def test_region_suffix_resolves_base_language():
    hass = _fake_hass("cs-CZ")
    assert notif_msg(hass, "severity_title_high") == "Bezpečnostní výstraha"


@pytest.mark.parametrize("language", ["zh-Hans", "zh-CN", "zh-SG", "zh"])
def test_simplified_chinese_resolves_chinese_string(language: str):
    hass = _fake_hass(language)
    assert notif_msg(hass, "severity_title_high") == "安全警报"


@pytest.mark.parametrize("language", ["zh-Hant", "zh-TW", "zh-HK"])
def test_traditional_chinese_falls_back_to_english(language: str):
    hass = _fake_hass(language)
    assert notif_msg(hass, "severity_title_high") == "Security Alert"


def test_unknown_key_returns_the_key_itself():
    assert notif_msg(None, "no_such_message_id") == "no_such_message_id"


def test_format_kwargs_are_applied():
    hass = _fake_hass("cs")
    result = notif_msg(hass, "subtitle_entry_open_alarm_disarmed", entry_name="Dveře")
    assert "Dveře" in result
    assert "{" not in result


def test_extra_kwargs_are_ignored():
    """Czech drops ``{plural}``; the unused kwarg must not raise."""
    hass = _fake_hass("cs")
    result = notif_msg(hass, "batch_message", count=1, plural="s", type_summary="Pohyb")
    assert "Pohyb" in result
    assert "{" not in result


@pytest.mark.parametrize("count", [1, 2, 4, 5, 12])
def test_czech_batch_message_reads_right_for_every_count(count: int) -> None:
    """
    The Czech batch header does not inflect a noun by the count (#965).

    "novinka / novinky / novinek" follows the count (1, 2-4, 5+), and the old
    "{count} novinek" was wrong for 1-4, the usual batch size.
    """
    result = notif_msg(
        _fake_hass("cs"), "batch_message", count=count, plural="s", type_summary="Pohyb"
    )
    assert result == f"Novinky z domova ({count}): Pohyb."


# The exact kwarg names each notifier.py call site supplies per message key.
# Every template's placeholders (in every language) must be a subset of these,
# or notif_msg would have to fall back at notification time. Keys absent here
# are rendered without kwargs and must contain no placeholders at all.
_CALL_SITE_KWARGS: dict[str, set[str]] = {
    "subtitle_appliance_finished": {"appliance"},
    "subtitle_entry_open_alarm_disarmed": {"entry_name"},
    "subtitle_power_deviation": {"appliance", "direction"},
    "subtitle_reading_deviation": {"appliance", "direction"},
    "subtitle_entry_open": {"entity"},
    "subtitle_motion_night_alarm_disarmed": {"sensor"},
    "subtitle_motion_alarm_disarmed_home": {"sensor"},
    "subtitle_motion_night_away": {"sensor"},
    "subtitle_motion_away": {"sensor"},
    "subtitle_motion_no_camera": {"sensor"},
    "subtitle_state_open_for": {"entity", "duration"},
    "subtitle_state_unlocked_for": {"entity", "duration"},
    "subtitle_state_unchanged_for": {"entity", "duration"},
    "duration_hours_short": {"hours"},
    "duration_minutes_short": {"minutes"},
    "fallback_message": {"summary", "entity", "action_hint"},
    "persistent_fallback": {"summary", "severity", "entities", "hint"},
    "batch_message": {"count", "plural", "type_summary"},
    "batch_more": {"count"},
    "also_line": {"names"},
    "canary_would_run": {"actions", "targets"},
    "action_ran": {"actions", "targets"},
    "action_tried": {"actions", "targets"},
    "action_unconfirmed": {"actions", "targets"},
    "undo_done": {"targets"},
    "execute_done": {"actions", "targets"},
    "execute_unconfirmed": {"actions", "targets"},
    "execute_failed": {"actions", "targets"},
    "execute_needs_you": {"actions", "targets"},
    "execute_unavailable": {"targets"},
    "execute_no_longer_due": {"targets"},
    "execute_not_run": {"actions", "targets"},
    "execute_presence_unknown": {"targets"},
    "line_away": {"targets", "minutes"},
    "undo_failed": {"targets"},
    "also_more": {"count"},
    "digest_message": {"count", "plural", "sev_summary"},
    "snooze_confirm_message": {"friendly"},
    "body_appliance_power": {"appliance", "power", "duration", "threshold"},
    "type_appliance_away": {"appliance"},
    "body_appliance_away": {"appliance", "power"},
    "body_plug_on_while_away": {"plugs", "minutes"},
    "body_plugs_on_while_away": {"plugs", "minutes"},
    "body_appliance_power_explained": {
        "appliance",
        "power",
        "duration",
        "threshold",
        "note",
    },
    "body_hvac_expected": {"demand", "outdoor"},
    "hvac_outdoor": {"temp"},
    "body_power_watts": {"watts"},
    "body_duration_min": {"minutes"},
    "body_threshold_min": {"minutes"},
    "body_alarm_camera_seen_ago": {"camera", "minutes"},
    "body_alarm_camera_seen": {"camera"},
    "body_pet_seen_ago": {"camera", "animal", "minutes"},
    "body_pet_seen": {"camera", "animal"},
    "body_alarm_disarmed_since": {"since"},
    "body_entry_alarm_since": {"since"},
    "body_entry_open_alarm": {"entry", "alarm"},
    "disarm_since_other_day": {"date", "time"},
    "body_baseline_values": {"appliance", "cur", "unit", "base", "pct", "cta"},
    "body_baseline_pct_above": {"pct"},
    "body_baseline_pct_below": {"pct"},
    "body_baseline_noval": {"appliance", "noun", "direction", "cta"},
    "body_baseline_noval_pct": {"appliance", "noun", "pct", "direction", "cta"},
    "body_stale_person": {"name", "age"},
    "body_stale_sensor": {"name", "age"},
    "also_unknown_person": {"camera"},
    "age_days_few": {"count"},
    "age_days_many": {"count"},
    "age_hours_few": {"count"},
    "age_hours_many": {"count"},
    "summary_device_minutes": {"name", "minutes"},
    "summary_security_devices_one": {"count", "minutes", "listed"},
    "summary_security_devices_few": {"count", "minutes", "listed"},
    "summary_security_devices_many": {"count", "minutes", "listed"},
    "summary_network_guest_network_idle_one": {"days"},
    "summary_network_guest_network_idle_few": {"days"},
    "summary_network_guest_network_idle_many": {"days"},
    "summary_zigbee_permit_join_open": {"ids"},
    "summary_zigbee_permit_join_open_away": {"ids"},
    "summary_addons_exposed_one": {"count", "listed"},
    "summary_addons_exposed_few": {"count", "listed"},
    "summary_addons_exposed_many": {"count", "listed"},
    "summary_addons_unprotected_one": {"count", "listed"},
    "summary_addons_unprotected_few": {"count", "listed"},
    "summary_addons_unprotected_many": {"count", "listed"},
    "summary_tokens_stale_one": {"count", "age", "listed"},
    "summary_tokens_stale_few": {"count", "age", "listed"},
    "summary_tokens_stale_many": {"count", "age", "listed"},
    "summary_webhooks_public_one": {"count", "listed"},
    "summary_webhooks_public_few": {"count", "listed"},
    "summary_webhooks_public_many": {"count", "listed"},
    "summary_router_updates_one": {"count", "listed"},
    "summary_router_updates_few": {"count", "listed"},
    "summary_router_updates_many": {"count", "listed"},
    "summary_radio_updates_one": {"count", "listed"},
    "summary_radio_updates_few": {"count", "listed"},
    "summary_radio_updates_many": {"count", "listed"},
    "summary_discovered_devices_one": {"count", "listed"},
    "summary_discovered_devices_few": {"count", "listed"},
    "summary_discovered_devices_many": {"count", "listed"},
    "summary_guest_clients_one": {"count", "listed"},
    "summary_guest_clients_few": {"count", "listed"},
    "summary_guest_clients_many": {"count", "listed"},
    "summary_item_days": {"name", "days"},
    "summary_webhook_critical_item": {"name"},
    "summary_discovered_item": {"name", "handler", "source"},
    "summary_and_more_one": {"count"},
    "summary_and_more_few": {"count"},
    "summary_and_more_many": {"count"},
    "summary_age_days_one": {"days"},
    "summary_age_days_few": {"days"},
    "summary_age_days_many": {"days"},
    "summary_sentence": {"text"},
    "summary_new_admins_one": {"listed"},
    "summary_new_admins_few": {"listed"},
    "summary_new_admins_many": {"listed"},
    "summary_new_tokens_one": {"listed"},
    "summary_new_tokens_few": {"listed"},
    "summary_new_tokens_many": {"listed"},
    "summary_unknown_devices_plain_one": {"listed"},
    "summary_unknown_devices_plain_few": {"listed"},
    "summary_unknown_devices_plain_many": {"listed"},
    "summary_unknown_devices_away_one": {"listed"},
    "summary_unknown_devices_away_few": {"listed"},
    "summary_unknown_devices_away_many": {"listed"},
    "summary_unknown_devices_night_one": {"listed"},
    "summary_unknown_devices_night_few": {"listed"},
    "summary_unknown_devices_night_many": {"listed"},
    "summary_radio_new_devices_plain_one": {"listed"},
    "summary_radio_new_devices_plain_few": {"listed"},
    "summary_radio_new_devices_plain_many": {"listed"},
    "summary_radio_new_devices_away_one": {"listed"},
    "summary_radio_new_devices_away_few": {"listed"},
    "summary_radio_new_devices_away_many": {"listed"},
    "summary_zwave_class_item": {"label", "name"},
    "summary_zwave_security_devices_one": {"listed"},
    "summary_zwave_security_devices_few": {"listed"},
    "summary_zwave_security_devices_many": {"listed"},
    "summary_zwave_s0_devices_one": {"listed"},
    "summary_zwave_s0_devices_few": {"listed"},
    "summary_zwave_s0_devices_many": {"listed"},
    "summary_upnp_router_named": {"names"},
    "summary_upnp_enabled": {"how", "subject"},
    "summary_upnp_enabled_with_mappings": {"mappings", "sentence"},
    "summary_upnp_open_mappings_one": {"count"},
    "summary_upnp_open_mappings_few": {"count"},
    "summary_upnp_open_mappings_many": {"count"},
    "summary_upnp_added_one": {"count"},
    "summary_upnp_added_few": {"count"},
    "summary_upnp_added_many": {"count"},
    "summary_upnp_added_total_one": {"count", "total"},
    "summary_upnp_added_total_few": {"count", "total"},
    "summary_upnp_added_total_many": {"count", "total"},
    "summary_upnp_mappings_one": {"count"},
    "summary_upnp_mappings_few": {"count"},
    "summary_upnp_mappings_many": {"count"},
    "summary_usage_upload_ratio": {"current", "name", "times", "usual"},
    "summary_usage_upload_zero": {"current", "name"},
    "summary_usage_download_ratio": {"current", "name", "times", "usual"},
    "summary_usage_download_zero": {"current", "name"},
    "summary_sensitive_exposed_one": {"count", "holds", "parts"},
    "summary_sensitive_exposed_few": {"count", "holds", "parts"},
    "summary_sensitive_exposed_many": {"count", "holds", "parts"},
    "summary_sensitive_part_plain": {"assistant", "ids"},
    "summary_sensitive_part_no_pin": {"assistant", "ids"},
    "summary_sensitive_part_outside_one": {"agents", "assistant", "ids"},
    "summary_sensitive_part_outside_few": {"agents", "assistant", "ids"},
    "summary_sensitive_part_outside_many": {"agents", "assistant", "ids"},
    "summary_sensitive_part_unverified": {"assistant", "ids"},
    "summary_sensitive_group_holds": {"group", "members"},
    "summary_sensitive_relay_moves": {"members", "relay"},
}


def test_placeholders_match_what_call_sites_supply():
    """
    Template placeholders must never exceed the call site's kwargs.

    ``_DUMMY_KWARGS``-based formatting cannot catch a template that grows a
    placeholder the real call site does not pass (e.g. adding ``{severity}``
    to ``fallback_message``); this contract test does.
    """
    for language, table in _MESSAGES.items():
        for key, template in table.items():
            supplied = _CALL_SITE_KWARGS.get(key, set())
            assert _placeholders(template) <= supplied, (language, key)


def test_bad_placeholder_degrades_instead_of_crashing(monkeypatch):
    """A typo'd placeholder in a translation must not raise on the alert path."""
    monkeypatch.setitem(
        _MESSAGES["cs"], "snooze_confirm_message", "Potlačit '{freindly}'?"
    )
    hass = _fake_hass("cs")
    result = notif_msg(hass, "snooze_confirm_message", friendly="Pohyb")
    # Falls back to the (valid) English template rather than raising.
    assert "Pohyb" in result
    assert result == _MESSAGES["en"]["snooze_confirm_message"].format(friendly="Pohyb")


def test_unknown_key_with_kwargs_is_never_formatted():
    """Data-derived ids must not be treated as format templates."""
    assert notif_msg(None, "{count}", count=9) == "{count}"


@pytest.mark.parametrize(
    ("count", "category"),
    [
        (0, "many"),
        (1, "one"),
        (2, "few"),
        (4, "few"),
        (5, "many"),
        (11, "many"),
        (12, "many"),
        (14, "many"),
        (21, "many"),
        (22, "few"),
        (25, "many"),
        (101, "many"),
        (112, "many"),
    ],
)
def test_plural_category_follows_czech_cardinals(count: int, category: str) -> None:
    """1 / 2-4 / the rest, with the teens (11-14) counting as "many"."""
    assert notif_plural_category(count) == category


def test_english_few_and_many_plurals_read_the_same() -> None:
    """One call site picks the category; English only distinguishes "one"."""
    english = _MESSAGES["en"]
    for stem in ("age_days", "age_hours", "summary_security_devices"):
        assert english[f"{stem}_few"] == english[f"{stem}_many"], stem


def test_czech_plural_forms_are_distinct_where_the_grammar_needs_it() -> None:
    czech = _MESSAGES["cs"]
    forms = {
        czech[f"summary_security_devices_{category}"]
        for category in ("one", "few", "many")
    }
    assert len(forms) == 3
    assert czech["age_days_few"] != czech["age_days_many"]
    assert czech["age_hours_few"] != czech["age_hours_many"]


def test_notif_language_resolves_base_language_and_falls_back() -> None:
    assert notif_language(None) == "en"
    assert notif_language(_fake_hass("cs")) == "cs"
    assert notif_language(_fake_hass("cs-CZ")) == "cs"
    assert notif_language(_fake_hass("de")) == "en"


def test_the_low_side_threshold_label_is_translated():
    """Each language that names the high side names the low side (#958)."""
    key = "type_sensor_threshold_condition_below"
    assert notif_msg(_fake_hass("en"), key) == "Sensor below threshold"
    assert notif_msg(_fake_hass("cs"), key) == "Senzor klesl pod práh"
    assert notif_msg(_fake_hass("zh-Hans"), key) == "传感器低于阈值"


def test_every_built_in_rule_type_has_a_curated_label():
    """A built-in rule without a label shows its English slug in every language (#965)."""
    from custom_components.home_generative_agent.sentinel import (  # noqa: PLC0415
        rules as rules_pkg,
    )

    rule_ids = set()
    for path in Path(rules_pkg.__file__).parent.glob("*.py"):
        rule_ids.update(re.findall(r'rule_id\s*=\s*"([a-z0-9_]+)"', path.read_text()))
    assert len(rule_ids) > 30
    assert sorted(rule_ids - set(_KNOWN_TYPE_LABEL_KEYS)) == []


_BUTTON_KEYS = (
    "action_confirm",
    "action_cancel",
    "action_trust_device",
    "action_ask_agent",
    "action_arm_alarm",
    "action_execute",
    "action_undo",
    "action_false_alarm",
    "action_snooze_24h",
    "action_snooze_always",
)


@pytest.mark.parametrize("language", ["cs", "zh"])
def test_button_titles_are_translated(language: str):
    english = _MESSAGES[_DEFAULT_LANGUAGE]
    table = _MESSAGES[language]
    for key in _BUTTON_KEYS:
        assert table[key], key
        assert table[key] != english[key], key
