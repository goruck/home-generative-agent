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
from custom_components.home_generative_agent.sentinel.notifier import _network_summary
from custom_components.home_generative_agent.sentinel.owed import SEEN_WHILE_SILENCED
from custom_components.home_generative_agent.sentinel.rules.ha_cloud_remote_ui_enabled import (
    HaCloudRemoteUiEnabledRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_failed_logins import (
    HaFailedLoginsRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_http_proxy_misconfigured import (
    HaHttpProxyMisconfiguredRule,
)
from custom_components.home_generative_agent.sentinel.rules.ha_trusted_networks_bypass_login import (
    HaTrustedNetworksBypassLoginRule,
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
from custom_components.home_generative_agent.sentinel.rules.zigbee_permit_join_open import (
    ZigbeePermitJoinOpenRule,
)
from custom_components.home_generative_agent.sentinel.rules.zwave_inclusion_active import (
    ZwaveInclusionActiveRule,
)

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
