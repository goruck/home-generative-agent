"""Rule: the router accepts UPnP requests, so any device can open ports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from custom_components.home_generative_agent.sentinel.network_summaries import (
    stored_summary,
)
from custom_components.home_generative_agent.snapshot.network import posture_cap

from .network_common import (
    POSTURE_COOLDOWN_MINUTES,
    make_finding,
    posture,
)

if TYPE_CHECKING:
    from custom_components.home_generative_agent.sentinel.models import AnomalyFinding
    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
    )


class NetworkUpnpEnabledRule:
    """UPnP lets any device on the LAN expose itself to the internet unasked."""

    rule_id = "network_upnp_enabled"
    requires = frozenset({posture_cap("upnp_enabled")})
    cooldown_minutes = POSTURE_COOLDOWN_MINUTES

    def evaluate(self, snapshot: FullStateSnapshot) -> list[AnomalyFinding]:
        """Return one standing finding while UPnP is observed on."""
        section = posture(snapshot)
        if not section.get("upnp_enabled"):
            return []
        evidence_source = str(section.get("upnp_evidence") or "ssdp")
        names = [str(n) for n in section.get("upnp_gateway_names") or []]
        count = section.get("upnp_port_mapping_count")
        display: dict[str, object] = {"gateways": names, "evidence": evidence_source}
        if isinstance(count, int) and not isinstance(count, bool):
            display["port_mapping_count"] = count
        evidence = {"upnp_enabled": True}
        return [
            make_finding(
                self.rule_id,
                severity="medium",
                evidence=evidence,
                display=display,
                summary=stored_summary(self.rule_id, evidence, display),
                suggested_actions=[
                    (
                        "Turn off UPnP in your router's settings and forward only "
                        "the ports you need by hand"
                    ),
                    (
                        "If a game console or app needs UPnP, check the router's "
                        "port-mapping list for anything you do not recognize"
                    ),
                ],
            )
        ]
