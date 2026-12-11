"""Schema for LLM discovery output (advisory only)."""

from __future__ import annotations

import voluptuous as vol

DISCOVERY_SCHEMA_VERSION = 1

DISCOVERY_OUTPUT_SCHEMA = vol.Schema(
    {
        vol.Required("schema_version"): vol.In([DISCOVERY_SCHEMA_VERSION]),
        vol.Required("generated_at"): str,
        vol.Required("model"): str,
        vol.Required("candidates"): [
            {
                vol.Required("candidate_id"): str,
                vol.Required("title"): str,
                vol.Required("summary"): str,
                vol.Required("evidence_paths"): [str],
                vol.Required("pattern"): str,
                vol.Required("confidence_hint"): vol.All(
                    vol.Coerce(float), vol.Range(min=0.0, max=1.0)
                ),
                vol.Optional("suggested_type"): str,
                vol.Optional("semantic_key"): str,
                vol.Optional("dedupe_reason"): str,
                # Set by sanitize_environmental_candidate at ingestion;
                # declared so a stored payload round-tripped through this
                # PREVENT_EXTRA schema is not rejected (red-team review).
                vol.Optional("environmental_context_stripped"): bool,
                # Set by the discovery engine when it resolved and cited the
                # battery sensor a low-battery candidate only named (issue
                # #571); declared for the same round-trip reason as above.
                vol.Optional("evidence_backfilled"): bool,
                # Written by the discovery engine: the device class Home
                # Assistant reports for each cited motion or environmental
                # sensor (issues #961, #962). The engine drops whatever the
                # model put here before it writes its own; declared for the
                # same round-trip reason as above.
                vol.Optional("evidence_device_classes"): {str: str},
            }
        ],
        # Written by the discovery engine when the cycle finished; declared so
        # a stored payload round-trips, as the candidate fields above are.
        vol.Optional("completed_at"): str,
        vol.Optional("filtered_candidates"): [
            {
                vol.Required("candidate_id"): str,
                vol.Optional("semantic_key"): str,
                vol.Required("dedupe_reason"): str,
            }
        ],
    }
)
