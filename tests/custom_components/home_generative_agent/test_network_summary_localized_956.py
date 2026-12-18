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
from custom_components.home_generative_agent.sentinel.rules.ha_new_admin_or_token import (
    HaNewAdminOrTokenRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_sensitive_entity_exposed_without_pin import (
    HaSensitiveEntityExposedWithoutPinRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_trusted_networks_bypass_login import (
    HaTrustedNetworksBypassLoginRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_webhook_automation_public import (
    HaWebhookAutomationPublicRule,
)
from custom_components.home_generative_agent.sentinel.rules.network_client_usage_anomaly import (
    NetworkClientUsageAnomalyRule,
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
from custom_components.home_generative_agent.sentinel.rules.network_unknown_device_joined import (
    NetworkUnknownDeviceJoinedRule,
)
from custom_components.home_generative_agent.sentinel.rules.network_upnp_enabled import (
    NetworkUpnpEnabledRule,
)
from custom_components.home_generative_agent.sentinel.rules.network_upnp_port_mapping_added import (
    NetworkUpnpPortMappingAddedRule,
)
from custom_components.home_generative_agent.sentinel.rules.radio_coordinator_update_pending import (
    RadioCoordinatorUpdatePendingRule,
)
from custom_components.home_generative_agent.sentinel.rules.radio_new_device_joined import (
    RadioNewDeviceJoinedRule,
)
from custom_components.home_generative_agent.sentinel.rules.zigbee_permit_join_open import (
    ZigbeePermitJoinOpenRule,
)
from custom_components.home_generative_agent.sentinel.rules.zwave_inclusion_active import (
    ZwaveInclusionActiveRule,
)
from custom_components.home_generative_agent.sentinel.rules.zwave_insecure_security_class import (
    ZwaveInsecureSecurityClassRule,
)

from .test_rules_client_usage import MB, _usual
from .test_rules_client_usage import _client as _usage_client
from .test_rules_client_usage import _snapshot as _usage_snapshot
from .test_rules_guest_client import _guest
from .test_rules_guest_client import _snapshot as _guest_snapshot
from .test_rules_network import _entity
from .test_rules_network import _snapshot as _network_snapshot
from .test_rules_radio import _device
from .test_rules_radio import _snapshot as _radio_snapshot
from .test_rules_router import _client as _router_client
from .test_rules_router import _snapshot as _router_snapshot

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

_EXPOSED = {
    "conversation": ["lock.front"],
    "cloud.alexa": ["cover.all_covers", "lock.front"],
}
_SENSITIVE: dict[str, dict[str, Any]] = {
    "no_pin": {
        "exposed_sensitive_entities": _EXPOSED,
        "critical_action_pin_enabled": False,
    },
    "one_outside": {
        "exposed_sensitive_entities": _EXPOSED,
        "critical_action_pin_enabled": True,
        "assist_agents_outside_pin": ["conversation.ollama"],
    },
    "two_outside": {
        "exposed_sensitive_entities": _EXPOSED,
        "critical_action_pin_enabled": True,
        "assist_agents_outside_pin": ["conversation.a", "conversation.b"],
    },
    "unverified": {
        "exposed_sensitive_entities": _EXPOSED,
        "critical_action_pin_enabled": True,
    },
    "groups_and_relays": {
        "exposed_sensitive_entities": {
            "cloud.google_assistant": ["cover.all_covers", "switch.garage_relay"],
        },
        "exposed_sensitive_groups": {
            "cover.all_covers": [f"cover.c{i}" for i in range(5)],
        },
        "exposed_sensitive_relays": {"switch.garage_relay": ["cover.garage"]},
        "critical_action_pin_enabled": True,
        "assist_agents_outside_pin": [],
    },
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
    *[
        (
            f"admin_token_{admins}_{tokens}",
            (
                lambda admins=admins, tokens=tokens: _one(
                    HaNewAdminOrTokenRule().evaluate(
                        _network_snapshot(
                            ha_security={
                                "new_admin_users": [f"admin{i}" for i in range(admins)],
                                "new_long_lived_tokens": [
                                    f"token{i}" for i in range(tokens)
                                ],
                            }
                        )
                    )
                )
            ),
        )
        for admins, tokens in ((1, 1), (2, 0), (0, 5), (3, 2))
    ],
    *[
        (
            f"unknown_devices_{n}_{home}_{night}",
            (
                lambda n=n, home=home, night=night: _one(
                    NetworkUnknownDeviceJoinedRule(grace_minutes=0).evaluate(
                        _router_snapshot(
                            [
                                _router_client(f"c{i:02}", connected=i != 1)
                                for i in range(n)
                            ],
                            [f"c{i:02}" for i in range(n)],
                            anyone_home=home,
                            is_night=night,
                        )
                    )
                )
            ),
        )
        for n, home, night in ((1, True, False), (3, False, False), (12, True, True))
    ],
    *[
        (
            f"radio_new_{n}_{home}",
            (
                lambda n=n, home=home: _one(
                    RadioNewDeviceJoinedRule().evaluate(
                        _radio_snapshot(
                            devices=[
                                _device(f"d{i}", manufacturer="IKEA", model="E1812")
                                for i in range(n)
                            ],
                            new_devices=[f"zigbee:d{i}" for i in range(n)],
                            anyone_home=home,
                        )
                    )
                )
            ),
        )
        for n, home in ((1, True), (2, False), (5, True))
    ],
    *[
        (
            f"zwave_{security}_{s0}",
            (
                lambda security=security, s0=s0: _one(
                    ZwaveInsecureSecurityClassRule().evaluate(
                        _radio_snapshot(
                            devices=[
                                _device(
                                    f"lock{i}",
                                    "zwave",
                                    name=f"Lock {i}",
                                    security=True,
                                    security_class=("none", "s0")[i % 2],
                                )
                                for i in range(security)
                            ]
                            + [
                                _device(
                                    f"sw{i}",
                                    "zwave",
                                    name=f"Switch {i}",
                                    security_class="s0",
                                )
                                for i in range(s0)
                            ]
                        )
                    )
                )
            ),
        )
        for security, s0 in ((1, 0), (0, 3), (2, 1), (12, 0))
    ],
    *[
        (
            f"upnp_enabled_{source}_{len(names)}_{count}",
            (
                lambda source=source, names=names, count=count: _one(
                    NetworkUpnpEnabledRule().evaluate(
                        _network_snapshot(
                            posture={
                                "upnp_enabled": True,
                                "upnp_evidence": source,
                                "upnp_gateway_names": names,
                                **(
                                    {}
                                    if count is None
                                    else {"upnp_port_mapping_count": count}
                                ),
                            }
                        )
                    )
                )
            ),
        )
        for source, names, count in (
            ("ssdp", [], None),
            ("integration", ["eero"], 1),
            ("discovery_flow", ["a", "b", "c"], 3),
            ("eero", ["eero"], 0),
            ("mystery", [], 7),
        )
    ],
    *[
        (
            f"upnp_added_{added}_{total}",
            (
                lambda added=added, total=total: _one(
                    NetworkUpnpPortMappingAddedRule().evaluate(
                        _network_snapshot(
                            posture={
                                "upnp_port_mappings_added": added,
                                **(
                                    {}
                                    if total is None
                                    else {"upnp_port_mapping_count": total}
                                ),
                            }
                        )
                    )
                )
            ),
        )
        for added, total in ((1, None), (2, 1), (5, 9))
    ],
    *[
        (
            f"usage_{figure}_{usual}",
            (
                lambda figure=figure, usual=usual: _one(
                    NetworkClientUsageAnomalyRule().evaluate(
                        _usage_snapshot(
                            [
                                _usage_client(
                                    "a",
                                    **{
                                        "up"
                                        if figure == "data_up_day_bytes"
                                        else "down": (3_200 * MB)
                                    },
                                )
                            ],
                            _usual("a", figure, usual),
                        )
                    )
                )
            ),
        )
        for figure, usual in (
            ("data_up_day_bytes", 800 * MB),
            ("data_down_day_bytes", 100 * MB),
            ("data_up_day_bytes", 0),
        )
    ],
    *[
        (
            f"sensitive_{label}",
            (
                lambda security=security: _one(
                    HaSensitiveEntityExposedWithoutPinRule().evaluate(
                        _network_snapshot(ha_security=security)
                    )
                )
            ),
        )
        for label, security in _SENSITIVE.items()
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


def _case(name: str) -> AnomalyFinding:
    return dict(_CASES)[name]()


def test_czech_admin_and_token_sentence() -> None:
    assert _network_summary(_case("admin_token_1_1"), _hass("cs")) == (
        "Nový účet správce: admin0; nový dlouhodobý přístupový token: token0."
    )
    assert _network_summary(_case("admin_token_0_5"), _hass("cs")) == (
        "Nové dlouhodobé přístupové tokeny: token0, token1, token2, token3, token4."
    )


def test_czech_pin_gate_wording_names_each_case() -> None:
    no_pin = _network_summary(_case("sensitive_no_pin"), _hass("cs")) or ""
    assert "lock.front pro Assist bez PINu pro kritické akce" in no_pin
    one = _network_summary(_case("sensitive_one_outside"), _hass("cs")) or ""
    assert "nepokrývá agenta pipeline conversation.ollama" in one
    unverified = _network_summary(_case("sensitive_unverified"), _hass("cs")) or ""
    assert "kde nelze ověřit pokrytí PINem pro kritické akce" in unverified


def test_czech_zwave_second_clause_stays_lowercase() -> None:
    text = _network_summary(_case("zwave_2_1"), _hass("cs")) or ""
    assert text.startswith("Bezpečnostní zařízení Z-Wave bez S2: Lock 0 (bez")
    assert "; zařízení Z-Wave se starším zabezpečením S0: Switch 0." in text
    alone = _network_summary(_case("zwave_0_3"), _hass("cs")) or ""
    assert alone.startswith("Zařízení Z-Wave se starším zabezpečením S0: ")


def test_presence_context_stays_out_of_the_anomaly_id() -> None:
    def radio(*, home: bool) -> AnomalyFinding:
        return _one(
            RadioNewDeviceJoinedRule().evaluate(
                _radio_snapshot(
                    devices=[_device("d0")],
                    new_devices=["zigbee:d0"],
                    anyone_home=home,
                )
            )
        )

    assert radio(home=True).anomaly_id == radio(home=False).anomaly_id


@pytest.mark.parametrize(
    ("ftype", "evidence"),
    [
        # Stored before #956: no context or names in display.
        ("network_unknown_device_joined", {"names": ["Phone (wireless)"]}),
        ("radio_new_device_joined", {"device_keys": ["zigbee:d0"]}),
        ("zwave_insecure_security_class", {"devices": {"d": "s0"}}),
        ("ha_sensitive_entity_exposed_without_pin", {"exposures": {"x": ["lock.a"]}}),
        # Malformed.
        ("ha_new_admin_or_token", {"new_admin_users": "Guest"}),
        (
            "zwave_insecure_security_class",
            {"security_devices": [["Lock", "s2"]], "s0_devices": []},
        ),
        ("network_upnp_enabled", {"gateways": None, "evidence": "ssdp"}),
        ("network_upnp_port_mapping_added", {"added": True, "count": 3}),
        (
            "network_client_usage_anomaly",
            {"name": "TV", "direction": "sideways", "today_bytes": 1, "usual_bytes": 1},
        ),
        (
            "network_client_usage_anomaly",
            {
                "name": "TV",
                "direction": "upload",
                "today_bytes": 10**400,
                "usual_bytes": 1,
            },
        ),
        (
            "ha_sensitive_entity_exposed_without_pin",
            {
                "exposures": {"conversation": ["lock.a"]},
                "critical_action_pin_enabled": True,
                "assist_agents_outside_pin": None,
                "groups": {"g": None},
            },
        ),
    ],
)
def test_batch_3_old_or_malformed_evidence_falls_back(
    ftype: str, evidence: dict[str, Any]
) -> None:
    finding = AnomalyFinding(
        anomaly_id="old",
        type=ftype,
        severity="low",
        confidence=0.9,
        triggering_entities=[],
        evidence={**evidence, "summary": "Old sentence."},
        suggested_actions=[],
        is_sensitive=True,
    )
    assert _network_summary(finding, _hass("cs")) == "Old sentence."
