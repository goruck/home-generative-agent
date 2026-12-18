# ruff: noqa: S101
"""
Network / HA-security sentences re-rendered in the notification language (#956).

The contract for every rule here: rendered in English, the notifier's sentence
is exactly the one the rule stored (English installs keep the copy they had),
and in Czech and Chinese it differs from it. A finding stored without the
figures a branch needs falls back to the stored English sentence.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from custom_components.home_generative_agent.sentinel.models import AnomalyFinding
from custom_components.home_generative_agent.sentinel.network_summaries import (
    MAX_LISTED_ITEMS,
)
from custom_components.home_generative_agent.sentinel.notifier import _network_summary
from custom_components.home_generative_agent.sentinel.owed import SEEN_WHILE_SILENCED
from custom_components.home_generative_agent.sentinel.rules.ha_addon_exposed_port import (
    HaAddonExposedPortRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_addon_unprotected import (
    HaAddonUnprotectedRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_cloud_remote_ui_enabled import (
    HaCloudRemoteUiEnabledRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_failed_logins import (
    HaFailedLoginsRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_http_proxy_misconfigured import (
    HaHttpProxyMisconfiguredRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_long_lived_token_stale import (
    HaLongLivedTokenStaleRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_trusted_networks_bypass_login import (
    HaTrustedNetworksBypassLoginRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_webhook_automation_public import (
    HaWebhookAutomationPublicRule,
)
from custom_components.home_generative_agent.sentinel.rules.network_common import (
    MAX_LISTED_ITEMS as RULES_MAX_LISTED_ITEMS,
)
from custom_components.home_generative_agent.sentinel.rules.network_guest_client_present import (
    NetworkGuestClientPresentRule,
)
from custom_components.home_generative_agent.sentinel.rules.network_public_ip_changed import (
    NetworkPublicIpChangedRule,
)
from custom_components.home_generative_agent.sentinel.rules.network_router_posture import (
    NetworkDdnsEnabledRule,
    NetworkGuestNetworkIdleRule,
    NetworkProtectionDisabledRule,
    NetworkWpa3DisabledRule,
)
from custom_components.home_generative_agent.sentinel.rules.network_router_update_pending import (
    NetworkRouterUpdatePendingRule,
)
from custom_components.home_generative_agent.sentinel.rules.network_unconfigured_discovered_device import (
    NetworkUnconfiguredDiscoveredDeviceRule,
)
from custom_components.home_generative_agent.sentinel.rules.radio_coordinator_update_pending import (
    RadioCoordinatorUpdatePendingRule,
)
from custom_components.home_generative_agent.sentinel.rules.zigbee_permit_join_open import (
    ZigbeePermitJoinOpenRule,
)
from custom_components.home_generative_agent.sentinel.rules.zwave_inclusion_active import (
    ZwaveInclusionActiveRule,
)

from .test_rules_guest_client import _guest
from .test_rules_guest_client import _snapshot as _guest_snapshot
from .test_rules_network import _entity
from .test_rules_network import _snapshot as _network_snapshot
from .test_rules_radio import _snapshot as _radio_snapshot

if TYPE_CHECKING:
    from collections.abc import Callable


def _hass(language: str) -> Any:
    return SimpleNamespace(config=SimpleNamespace(language=language))


def _one(findings: list[AnomalyFinding]) -> AnomalyFinding:
    assert len(findings) == 1
    return findings[0]


_ZIGBEE = {
    "zigbee_permit_join": True,
    "zigbee_permit_join_entity_ids": ["switch.z2m_bridge_permit_join"],
}

# (case id, finding factory). Each factory runs the real rule.
_CASES: list[tuple[str, Callable[[], AnomalyFinding]]] = [
    (
        "cloud_remote_ui",
        lambda: _one(
            HaCloudRemoteUiEnabledRule().evaluate(
                _network_snapshot(ha_security={"cloud_remote_ui_enabled": True})
            )
        ),
    ),
    (
        "failed_logins",
        lambda: _one(
            HaFailedLoginsRule().evaluate(
                _network_snapshot(
                    ha_security={"failed_login_notification_present": True}
                )
            )
        ),
    ),
    (
        "trusted_networks",
        lambda: _one(
            HaTrustedNetworksBypassLoginRule().evaluate(
                _network_snapshot(ha_security={"trusted_networks_bypass_login": True})
            )
        ),
    ),
    (
        "ip_ban_disabled",
        lambda: _one(
            HaHttpProxyMisconfiguredRule().evaluate(
                _network_snapshot(ha_security={"http_ip_ban_enabled": False})
            )
        ),
    ),
    (
        "no_login_threshold",
        lambda: _one(
            HaHttpProxyMisconfiguredRule().evaluate(
                _network_snapshot(
                    ha_security={
                        "http_ip_ban_enabled": True,
                        "http_login_attempts_threshold": None,
                    }
                )
            )
        ),
    ),
    (
        "public_ip_changed",
        lambda: _one(
            NetworkPublicIpChangedRule().evaluate(
                _network_snapshot(
                    posture={"public_ip_changed": True, "public_ip_key": "ip_abc"}
                )
            )
        ),
    ),
    *[
        (
            f"guest_idle_{days}",
            (
                lambda days=days: _one(
                    NetworkGuestNetworkIdleRule(idle_days=1).evaluate(
                        _network_snapshot(
                            posture={
                                "guest_network_enabled": True,
                                "guest_network_idle_days": days,
                            }
                        )
                    )
                )
            ),
        )
        for days in (1, 3, 7, 22)
    ],
    (
        "wpa3",
        lambda: _one(
            NetworkWpa3DisabledRule().evaluate(
                _network_snapshot(posture={"wpa3_enabled": False})
            )
        ),
    ),
    (
        "protection",
        lambda: _one(
            NetworkProtectionDisabledRule().evaluate(
                _network_snapshot(posture={"malware_blocking_enabled": False})
            )
        ),
    ),
    (
        "protection_and_ads",
        lambda: _one(
            NetworkProtectionDisabledRule().evaluate(
                _network_snapshot(
                    posture={
                        "malware_blocking_enabled": False,
                        "ad_blocking_enabled": False,
                    }
                )
            )
        ),
    ),
    (
        "ddns",
        lambda: _one(
            NetworkDdnsEnabledRule().evaluate(
                _network_snapshot(posture={"ddns_enabled": True})
            )
        ),
    ),
    *[
        (
            f"zwave_{'away' if not home else 'home'}",
            (
                lambda home=home: _one(
                    ZwaveInclusionActiveRule().evaluate(
                        _radio_snapshot(
                            posture={"zwave_inclusion_active": True},
                            anyone_home=home,
                        )
                    )
                )
            ),
        )
        for home in (True, False)
    ],
    *[
        (
            f"zigbee_{'away' if not home else 'home'}",
            (
                lambda home=home: _one(
                    ZigbeePermitJoinOpenRule().evaluate(
                        _radio_snapshot(posture=_ZIGBEE, anyone_home=home)
                    )
                )
            ),
        )
        for home in (True, False)
    ],
    *[
        (
            f"addons_exposed_{n}",
            (
                lambda n=n: _one(
                    HaAddonExposedPortRule().evaluate(
                        _network_snapshot(
                            ha_security={
                                "addons_with_host_ports": {
                                    f"addon_{i}": [8000 + i, 22] for i in range(n)
                                },
                                "addon_names": {"addon_0": "Samba share"},
                            }
                        )
                    )
                )
            ),
        )
        for n in (1, 3, 5)
    ],
    *[
        (
            f"addons_unprotected_{n}",
            (
                lambda n=n: _one(
                    HaAddonUnprotectedRule().evaluate(
                        _network_snapshot(
                            ha_security={
                                "addons_unprotected": [f"addon_{i}" for i in range(n)],
                                "addon_names": {"addon_0": "Terminal & SSH"},
                            }
                        )
                    )
                )
            ),
        )
        for n in (1, 2, 6)
    ],
    *[
        (
            f"tokens_stale_{n}",
            (
                lambda n=n: _one(
                    HaLongLivedTokenStaleRule(stale_days=180).evaluate(
                        _network_snapshot(
                            ha_security={
                                "long_lived_token_age_days": {
                                    f"token {i}": 200 + i for i in range(n)
                                }
                                | {"fresh": 3}
                            }
                        )
                    )
                )
            ),
        )
        for n in (1, 4, 5)
    ],
    *[
        (
            f"webhooks_{critical}",
            (
                lambda critical=critical: _one(
                    HaWebhookAutomationPublicRule().evaluate(
                        _network_snapshot(
                            ha_security={
                                "webhook_automations_public": [
                                    "automation.open_garage",
                                    "automation.lights",
                                ],
                                "webhook_automations_critical": (
                                    ["automation.open_garage"] if critical else []
                                ),
                            }
                        )
                    )
                )
            ),
        )
        for critical in (True, False)
    ],
    (
        "router_updates",
        lambda: _one(
            NetworkRouterUpdatePendingRule().evaluate(
                _network_snapshot(
                    posture={
                        "router_update_pending": True,
                        "router_update_entities": ["update.eero_fw", "update.fritz_fw"],
                    },
                    entities=[
                        _entity(
                            "update.eero_fw",
                            "on",
                            friendly_name="eero Firmware",
                            platform="eero",
                            installed_version="7.1",
                            latest_version="7.2",
                        )
                    ],
                )
            )
        ),
    ),
    (
        "radio_updates",
        lambda: _one(
            RadioCoordinatorUpdatePendingRule().evaluate(
                _radio_snapshot(
                    posture={"coordinator_update_pending": ["update.zbt_1_firmware"]}
                )
            )
        ),
    ),
    (
        "discovered",
        lambda: _one(
            NetworkUnconfiguredDiscoveredDeviceRule().evaluate(
                _network_snapshot(
                    ha_security={
                        "discovered_unconfigured": [
                            {"handler": "reolink", "source": "dhcp", "title": ""},
                            {"handler": "hue", "source": "ssdp", "title": "Hue"},
                        ]
                    }
                )
            )
        ),
    ),
    *[
        (
            f"guests_{n}",
            (
                lambda n=n: _one(
                    NetworkGuestClientPresentRule().evaluate(
                        _guest_snapshot([_guest(f"g{i:02}") for i in range(n)])
                    )
                )
            ),
        )
        for n in (1, 3, 12)
    ],
]


@pytest.mark.parametrize(("case", "make"), _CASES, ids=[c for c, _ in _CASES])
def test_english_render_is_the_stored_sentence(
    case: str, make: Callable[[], AnomalyFinding]
) -> None:
    finding = make()
    stored = finding.evidence["summary"]
    assert _network_summary(finding, _hass("en")) == stored, case
    assert _network_summary(finding) == stored, case


@pytest.mark.parametrize("language", ["cs", "zh-Hans"])
@pytest.mark.parametrize(("case", "make"), _CASES, ids=[c for c, _ in _CASES])
def test_other_languages_render_their_own_sentence(
    case: str, make: Callable[[], AnomalyFinding], language: str
) -> None:
    finding = make()
    localized = _network_summary(finding, _hass(language))
    assert localized, case
    assert localized != finding.evidence["summary"], case


def test_czech_guest_idle_days_take_the_right_form() -> None:
    def czech(days: int) -> str:
        finding = _one(
            NetworkGuestNetworkIdleRule(idle_days=1).evaluate(
                _network_snapshot(
                    posture={
                        "guest_network_enabled": True,
                        "guest_network_idle_days": days,
                    }
                )
            )
        )
        return _network_summary(finding, _hass("cs")) or ""

    assert "už 1 den." in czech(1)
    assert "už 3 dny." in czech(3)
    assert "už 7 dní." in czech(7)


def test_zigbee_czech_keeps_the_entity_ids_and_presence() -> None:
    finding = _one(
        ZigbeePermitJoinOpenRule().evaluate(
            _radio_snapshot(posture=_ZIGBEE, anyone_home=False)
        )
    )
    assert _network_summary(finding, _hass("cs")) == (
        "Zigbee2MQTT přijímá nová zařízení, zatímco nikdo není doma "
        "(párování je zapnuté: switch.z2m_bridge_permit_join)."
    )


def test_presence_flag_stays_out_of_the_anomaly_id() -> None:
    rule = ZwaveInclusionActiveRule()
    home = _one(
        rule.evaluate(_radio_snapshot(posture={"zwave_inclusion_active": True}))
    )
    away = _one(
        rule.evaluate(
            _radio_snapshot(posture={"zwave_inclusion_active": True}, anyone_home=False)
        )
    )
    assert home.anomaly_id == away.anomaly_id


@pytest.mark.parametrize(
    ("ftype", "evidence"),
    [
        # Stored by a version before #956: no presence flag.
        (
            "zwave_inclusion_active",
            {"zwave_inclusion_active": True, "summary": "Old sentence."},
        ),
        (
            "zigbee_permit_join_open",
            {"entity_ids": ["switch.x"], "summary": "Old sentence."},
        ),
        ("network_guest_network_idle", {"summary": "Old sentence."}),
        ("ha_http_proxy_misconfigured", {"reason": "?", "summary": "Old sentence."}),
    ],
)
def test_missing_figures_fall_back_to_the_stored_sentence(
    ftype: str, evidence: dict[str, Any]
) -> None:
    finding = AnomalyFinding(
        anomaly_id="old",
        type=ftype,
        severity="low",
        confidence=0.9,
        triggering_entities=[],
        evidence=evidence,
        suggested_actions=[],
        is_sensitive=True,
    )
    assert _network_summary(finding, _hass("cs")) == "Old sentence."


def test_owed_replay_keeps_its_stored_sentence() -> None:
    """A replay's "Seen while ..." note must survive (owed.py, #799)."""
    finding = _one(
        NetworkPublicIpChangedRule().evaluate(
            _network_snapshot(
                posture={"public_ip_changed": True, "public_ip_key": "ip_abc"}
            )
        )
    )
    replay = "Seen while its alert was held back (10:00); it may have been undone."
    finding.evidence["summary"] = f"{replay} {finding.evidence['summary']}"
    finding.evidence[SEEN_WHILE_SILENCED] = True
    for language in ("en", "cs"):
        assert _network_summary(finding, _hass(language)) == finding.evidence["summary"]


def test_dynamic_rule_named_like_a_built_in_keeps_its_own_sentence() -> None:
    """A posture template rule's type may spell a built-in rule's id (#956)."""
    finding = AnomalyFinding(
        anomaly_id="dyn",
        type="network_ddns_enabled",
        severity="low",
        confidence=0.9,
        triggering_entities=[],
        evidence={
            "template_id": "network_posture_equals",
            "summary": "Dynamic DNS is off at the router.",
        },
        suggested_actions=[],
        is_sensitive=True,
    )
    for language in ("en", "cs"):
        assert _network_summary(finding, _hass(language)) == (
            "Dynamic DNS is off at the router."
        )


def test_listing_cap_matches_the_rules() -> None:
    assert MAX_LISTED_ITEMS == RULES_MAX_LISTED_ITEMS


def test_czech_list_sentences_keep_the_items_and_take_the_right_form() -> None:
    def czech(n: int) -> str:
        finding = _one(
            HaAddonUnprotectedRule().evaluate(
                _network_snapshot(
                    ha_security={
                        "addons_unprotected": [f"a{i}" for i in range(n)],
                        "addon_names": {"a0": "Terminal & SSH"},
                    }
                )
            )
        )
        return _network_summary(finding, _hass("cs")) or ""

    assert czech(1).startswith("1 doplněk běží")
    assert czech(1).endswith(": Terminal & SSH.")
    assert czech(3).startswith("3 doplňky běží")
    assert czech(5).startswith("5 doplňků běží")


def test_guest_overflow_tail_is_localized() -> None:
    finding = _one(
        NetworkGuestClientPresentRule().evaluate(
            _guest_snapshot([_guest(f"g{i:02}") for i in range(12)])
        )
    )
    assert finding.evidence["summary"].endswith(", and 2 more.")
    assert (_network_summary(finding, _hass("cs")) or "").endswith(", a 2 další.")
    assert (_network_summary(finding, _hass("zh-Hans")) or "").endswith("另外 2 个。")


def test_webhook_critical_marker_is_localized() -> None:
    finding = _one(
        HaWebhookAutomationPublicRule().evaluate(
            _network_snapshot(
                ha_security={
                    "webhook_automations_public": ["automation.open_garage"],
                    "webhook_automations_critical": ["automation.open_garage"],
                }
            )
        )
    )
    assert "automation.open_garage (může odemknout nebo otevřít vstup)" in (
        _network_summary(finding, _hass("cs")) or ""
    )


@pytest.mark.parametrize(
    "ftype",
    [
        "ha_addon_exposed_port",
        "ha_addon_unprotected",
        "ha_long_lived_token_stale",
        "ha_webhook_automation_public",
        "network_router_update_pending",
        "radio_coordinator_update_pending",
        "network_unconfigured_discovered_device",
        "network_guest_client_present",
    ],
)
def test_list_rules_stored_before_956_fall_back(ftype: str) -> None:
    """Router and radio updates stored no names before #956; others no lists."""
    finding = AnomalyFinding(
        anomaly_id="old",
        type=ftype,
        severity="low",
        confidence=0.9,
        triggering_entities=[],
        evidence={
            "entity_ids": ["update.x"],
            "versions": {"update.x": {"installed": "1", "latest": "2"}},
            "summary": "Old sentence.",
        },
        suggested_actions=[],
        is_sensitive=True,
    )
    assert _network_summary(finding, _hass("cs")) == "Old sentence."


def test_czech_overflow_tail_takes_the_omitted_counts_form() -> None:
    def tail(n: int) -> str:
        finding = _one(
            NetworkGuestClientPresentRule().evaluate(
                _guest_snapshot([_guest(f"g{i:02}") for i in range(n)])
            )
        )
        return (_network_summary(finding, _hass("cs")) or "").rsplit(", ", 1)[-1]

    assert tail(11) == "a 1 další."
    assert tail(14) == "a 4 další."
    assert tail(15) == "a 5 dalších."


@pytest.mark.parametrize(
    ("days", "phrase"), [(1, "1 den"), (3, "3 dny"), (30, "30 dní")]
)
def test_czech_token_age_threshold_takes_its_own_form(days: int, phrase: str) -> None:
    finding = _one(
        HaLongLivedTokenStaleRule(stale_days=days).evaluate(
            _network_snapshot(
                ha_security={"long_lived_token_age_days": {"a": 40, "b": 41}}
            )
        )
    )
    assert finding.evidence["summary"].startswith(
        f"2 long-lived access tokens older than {days} days: "
    )
    assert f"starší než {phrase}: " in (_network_summary(finding, _hass("cs")) or "")


@pytest.mark.parametrize(
    ("ftype", "evidence"),
    [
        (
            "ha_long_lived_token_stale",
            {"threshold_days": 180, "token_age_days": {"t": None}},
        ),
        ("ha_addon_exposed_port", {"addons": {"ssh": None}}),
        ("ha_webhook_automation_public", {"automations": ["a"], "critical": [{}]}),
        (
            "network_router_update_pending",
            {"entity_ids": [{}], "versions": {}, "names": {}},
        ),
    ],
)
def test_malformed_list_evidence_falls_back(
    ftype: str, evidence: dict[str, Any]
) -> None:
    finding = AnomalyFinding(
        anomaly_id="bad",
        type=ftype,
        severity="low",
        confidence=0.9,
        triggering_entities=[],
        evidence={**evidence, "summary": "Old sentence."},
        suggested_actions=[],
        is_sensitive=True,
    )
    assert _network_summary(finding, _hass("cs")) == "Old sentence."
