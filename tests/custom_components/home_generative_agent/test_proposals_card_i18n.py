# ruff: noqa: S101
"""
Checks for the in-card translation table of ``www/hga-proposals-card.js``.

The proposals card carries its own ``en``/``cs`` dictionary (PR #697); it is
a translation surface separate from ``translations/*.json`` and has no JS
test harness, so these tests read the module as text and, where ``node`` is
available, execute its helpers with stub browser globals.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_CARD_JS = (
    Path(__file__).resolve().parents[3]
    / "custom_components"
    / "home_generative_agent"
    / "www"
    / "hga-proposals-card.js"
)
_PLACEHOLDER_RE = re.compile(r"\{[a-z]+\}")
# ``key: "value",`` with the value optionally on its own line (long strings).
_ENTRY_RE = re.compile(r'^\s+([a-z_]+):\s*\n?\s*"((?:[^"\\]|\\.)*)",', re.MULTILINE)
_LANG_RE = re.compile(r"^  ([a-z]{2}): \{\n(.*?)^  \},", re.MULTILINE | re.DOTALL)

# Labels the card writes into innerHTML without escaping (static text only).
_INNER_HTML_KEYS = {
    "pipeline_title",
    "refresh",
    "sec_discovery",
    "sec_filtered",
    "sec_pending",
    "sec_history",
    "load_fail_discovery",
    "load_fail_filtered",
    "load_fail_pending",
    "load_fail_history",
    "no_discovery",
    "no_filtered",
    "no_pending",
    "no_history",
    "candidate_id",
    "type",
    "unspecified",
    "status",
    "rule_id",
    "covered_rule",
    "rule_state",
    "reason",
    "semantic_key",
    "unsupported_warn",
    "template_recorded",
    "active",
    "inactive",
    "threshold_only_night",
    "threshold_only_away",
    "threshold_only_home",
}

_NODE_STUB = r"""
const fs = require("node:fs");
const src = fs.readFileSync(process.argv[1], "utf8");
globalThis.window = globalThis;
globalThis.HTMLElement = class {};
globalThis.customElements = { define() {}, get() { return undefined; } };
const { Card, I18N } = new Function(
  src + "\n; return { Card: HgaProposalsCard, I18N: HGA_PROPOSALS_I18N };"
)();
const card = Object.create(Card.prototype);
card._hass = JSON.parse(process.argv[2]);
const calls = JSON.parse(process.argv[3]);
const out = { lang: card._lang(), keys: Object.keys(I18N), results: [] };
for (const [method, args] of calls) {
  out.results.push(card[method](...args));
}
process.stdout.write(JSON.stringify(out));
"""


def _table() -> dict[str, dict[str, str]]:
    src = _CARD_JS.read_text(encoding="utf-8")
    start = src.index("const HGA_PROPOSALS_I18N = {")
    end = src.index("\n};", start)
    table = {
        lang: dict(_ENTRY_RE.findall(body))
        for lang, body in _LANG_RE.findall(src[start:end])
    }
    assert set(table) >= {"en", "cs"}, sorted(table)
    assert len(table["en"]) > 50, "regex extracted too few entries"
    return table


def _run_card(hass: object, calls: list[tuple[str, list[object]]]) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    proc = subprocess.run(  # noqa: S603
        [node, "-e", _NODE_STUB, str(_CARD_JS), json.dumps(hass), json.dumps(calls)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.mark.parametrize("lang", ["cs", "zh"])
def test_card_i18n_keys_and_placeholders_match_en(lang: str) -> None:
    """Every language mirrors ``en`` key for key, with the same placeholders."""
    table = _table()
    en, other = table["en"], table[lang]
    assert set(en) == set(other), sorted(set(en) ^ set(other))
    for key, text in other.items():
        assert sorted(_PLACEHOLDER_RE.findall(text)) == sorted(
            _PLACEHOLDER_RE.findall(en[key])
        ), key
        assert text.strip(), key


def test_card_i18n_inner_html_labels_carry_no_markup() -> None:
    """Static labels are interpolated into innerHTML unescaped."""
    for lang, entries in _table().items():
        for key in _INNER_HTML_KEYS:
            assert key in entries, (lang, key)
            assert not re.search(r"[<>&{}]", entries[key]), (lang, key)


def test_card_t_inserts_parameter_values_literally() -> None:
    """
    ``_t`` must not treat ``$`` in a value as a replacement pattern.

    ``String.prototype.replaceAll`` with a string replacement expands ``$&``,
    ``$$``, ``$'`` and ``$```; candidate ids and error messages are untrusted
    text, and the pre-#697 template literals inserted them verbatim.
    """
    out = _run_card(
        {"language": "en"},
        [
            ("_t", ["promoting", {"id": "sensor_$&"}]),
            ("_t", ["promoting", {"id": "cand$'x"}]),
            ("_t", ["refresh_failed", {"msg": "$& boom"}]),
            ("_t", ["promote_result", {"r": "ok$$"}]),
        ],
    )
    assert out["results"] == [
        "Promoting sensor_$&...",
        "Promoting cand$'x...",
        "Refresh failed: $& boom",
        "Promote result: ok$$",
    ]


def test_card_says_not_loaded_when_the_services_are_missing() -> None:
    """
    A missing service means no entry is loaded, and the card says so.

    The card loads at startup whether or not entry setup succeeds, so Home
    Assistant's "Service ... not found" is what a failed setup looks like here.
    """
    not_found = {
        "code": "not_found",
        "message": "Service home_generative_agent.get_dynamic_rules not found.",
    }
    out = _run_card(
        {"language": "cs"},
        [
            ("_errorText", [not_found]),
            ("_errorText", [{"code": "home_assistant_error", "message": "boom"}]),
            ("_errorText", [{}]),
        ],
    )
    assert out["results"] == [
        "Home Generative Agent není načten.",
        "boom",
        "neznámá chyba",
    ]


def test_card_language_resolution_and_fallbacks() -> None:
    """hass.language wins, then hass.locale.language, then English."""
    assert _run_card(None, [])["lang"] == "en"
    assert _run_card({}, [])["lang"] == "en"
    assert _run_card({"language": "cs-CZ"}, [])["lang"] == "cs"
    assert _run_card({"language": "de"}, [])["lang"] == "en"
    assert _run_card({"locale": {"language": "cs"}}, [])["lang"] == "cs"
    # Only Simplified Chinese has a table; Traditional stays on English.
    assert _run_card({"language": "zh-Hans"}, [])["lang"] == "zh"
    assert _run_card({"language": "zh-CN"}, [])["lang"] == "zh"
    assert _run_card({"language": "zh-Hant"}, [])["lang"] == "en"
    assert _run_card({"language": "zh-HK"}, [])["lang"] == "en"
    out = _run_card(
        {"language": "cs"},
        [
            ("_statusLabel", ["approved"]),
            ("_statusLabel", ["weird_new"]),
            ("_dedupeReasonLabel", [None]),
            ("_dedupeReasonLabel", ["not_a_real_reason"]),
            ("_dedupeReasonLabel", ["cumulative_energy_sensor"]),
            ("_statusLabel", ["already_active"]),
        ],
    )
    assert out["results"] == [
        "schváleno",
        "weird_new",
        "Neznámé",
        "not_a_real_reason",
        "Kumulativní senzor energie (celkem kWh), nemůže se stát pravidlem",
        "už aktivní",
    ]


def _reading(**overrides: object) -> dict[str, object]:
    reading: dict[str, object] = {
        "sensor_entity_id": "sensor.crawlspace_temperature",
        "sensor_name": "Crawlspace Temperature",
        "threshold": 3.0,
        "side": "below",
        "unit": "°C",
        "require_night": False,
        "require_away": True,
        "require_home": False,
        "severity": "medium",
    }
    reading.update(overrides)
    return reading


def test_card_shows_a_threshold_rules_reading() -> None:
    """A pending threshold proposal says what its rule will check (#1157)."""
    out = _run_card(
        {"language": "en"},
        [
            ("_thresholdRuleLine", [_reading()]),
            (
                "_thresholdRuleLine",
                [_reading(side="above", threshold=35, unit=None, require_away=False)],
            ),
            ("_thresholdRuleLine", [_reading(require_night=True, sensor_name=None)]),
            ("_thresholdRuleLine", [None]),
            ("_thresholdRuleLine", [_reading(threshold="abc")]),
            # Number(null) is 0; a missing threshold is not "above 0".
            ("_thresholdRuleLine", [_reading(threshold=None)]),
        ],
    )
    assert out["results"] == [
        (
            '<div class="rule">Alerts when Crawlspace Temperature '
            "(sensor.crawlspace_temperature) is below 3 °C, only when nobody is home"
            "</div>"
        ),
        (
            '<div class="rule">Alerts when Crawlspace Temperature '
            "(sensor.crawlspace_temperature) is above 35</div>"
        ),
        (
            '<div class="rule">Alerts when sensor.crawlspace_temperature is below '
            "3 °C, only at night, only when nobody is home</div>"
        ),
        "",
        "",
        "",
    ]


def test_card_threshold_reading_escapes_names_and_units() -> None:
    """A sensor's name is user text and goes into innerHTML escaped."""
    out = _run_card(
        {"language": "cs"},
        [
            (
                "_thresholdRuleLine",
                [_reading(sensor_name="<img src=x onerror=alert(1)>", unit="<b>")],
            )
        ],
    )
    line = out["results"][0]
    assert "<img" not in line
    assert "<b>" not in line
    assert "&lt;img src=x onerror=alert(1)&gt;" in line
    assert "klesne pod" in line


# ---------------------------------------------------------------------------
# The card reads a candidate's camera as the server does (issue #1220)
# ---------------------------------------------------------------------------

_CAMERA_PATH_SETS: list[list[object]] = [
    ["entities[entity_ids contains camera.porch].recognized_people"],
    ["entities[entity_ids contains 'camera.porch'].state"],
    ["entities[camera.porch].state"],
    ["entities[entity_id=camera.porch].state"],
    ["camera_activity[camera_entity_id=porch].last_activity"],
    ["camera_activity[entity_id=camera.porch]"],
    ["'entities[camera.porch].state'"],
    ["  entities[ camera.porch ].state"],
    ["derived.is_night", "entities[camera.garage].state", "entities[camera.porch]"],
    # JS \s takes U+FEFF and Python \s does not: neither reader may.
    [
        "camera_activity[entity_id=﻿camera.porch].last_activity",
        "camera_activity[entity_id=camera.garage].last_activity",
    ],
    ["﻿entities[camera.porch].state"],
    ["\u0085entities[camera.porch].state"],
    ["entities[31].state", "camera_activity[3].x", "entities[camera.porch.state]"],
    ["entities[entity_id=sensor.camera_battery].state", None, 7],
    [],
    # Spellings seen in stored proposals (issue #1241).
    ["camera_activity[last_activity for camera.porch]"],
    ["camera_activity[entity_id camera.porch].recognized_people"],
    ["camera_activity[camera_entity_id = camera.porch].last_activity"],
    # Without the domain "for" names nothing certain.
    ["camera_activity[last_activity for porch]"],
]


def test_card_reads_the_camera_as_the_server_does() -> None:
    from custom_components.home_generative_agent.sentinel.evidence_paths import (  # noqa: PLC0415
        camera_evidence_entity_ids,
    )

    out = _run_card(
        {"language": "en"},
        [("_cameraEvidenceEntityIds", [paths]) for paths in _CAMERA_PATH_SETS],
    )
    expected = [camera_evidence_entity_ids(paths) for paths in _CAMERA_PATH_SETS]
    assert out["results"] == expected
    assert expected[0] == ["camera.porch"]
    assert expected[8] == ["camera.garage", "camera.porch"]
    assert expected[9] == ["camera.garage"]
    assert expected[-4:] == [["camera.porch"]] * 3 + [[]]


def test_card_does_not_take_an_unknown_person_draft_for_a_motion_rule() -> None:
    """
    An unknown-person draft was hidden behind a motion-without-camera rule.

    The server normalizes it to an unknown-person camera rule; inferring the
    motion rule's ID made the pending filter drop it once that rule was
    active (issue #1220 review).
    """
    paths = [
        "entities[entity_id=binary_sensor.hall_motion].state",
        "entities[camera.porch].state",
        "not derived.anyone_home",
    ]
    out = _run_card(
        {"language": "en"},
        [
            (
                "_inferRuleIdFromCandidate",
                [
                    {
                        "candidate_id": "c1",
                        "title": "Unknown person motion while away",
                        "summary": "An unknown person triggers motion.",
                        "evidence_paths": paths,
                    }
                ],
            ),
            (
                "_inferRuleIdFromCandidate",
                [
                    {
                        "candidate_id": "c2",
                        "title": "Motion with an idle camera",
                        "summary": "Motion with no camera activity.",
                        "evidence_paths": paths[:2],
                    }
                ],
            ),
        ],
    )
    assert out["results"] == [None, "motion_without_camera_camera_porch"]


def test_card_keeps_the_plain_motion_rule_for_a_named_camera() -> None:
    """Only a camera_activity path takes away-motion to the camera rule."""
    from custom_components.home_generative_agent.sentinel.evidence_paths import (  # noqa: PLC0415
        cites_camera_activity,
    )

    def candidate(camera_path: str) -> dict[str, object]:
        return {
            "candidate_id": "hall_motion_away",
            "title": "Motion while away",
            "summary": "Motion detected in the hall when nobody is home.",
            "evidence_paths": [
                "entities[entity_id=binary_sensor.hall_motion].state",
                "not derived.anyone_home",
                camera_path,
            ],
        }

    named = "entities[entity_ids contains camera.porch].snapshot_summary"
    activity = "camera_activity[camera_entity_id=camera.porch].last_activity"
    out = _run_card(
        {"language": "en"},
        [
            ("_inferRuleIdFromCandidate", [candidate(named)]),
            ("_inferRuleIdFromCandidate", [candidate(activity)]),
            *[("_citesCameraActivity", [paths]) for paths in _CAMERA_PATH_SETS],
        ],
    )
    assert out["results"][:2] == [
        "motion_detected_while_away",
        "motion_without_camera_camera_porch",
    ]
    assert out["results"][2:] == [
        cites_camera_activity(paths) for paths in _CAMERA_PATH_SETS
    ]


def test_card_refuses_unknown_person_any_presence_and_multi_camera_motion() -> None:
    """Proposals card returns null for #1241 unknown-person and multi-camera drafts."""
    unknown_any_presence = {
        "candidate_id": "outdoor_motion_unknown_person_alarm",
        "title": "Outdoor motion detected with unknown person while alarm is disarmed",
        "summary": "Motion near cameras with an unrecognized person.",
        "evidence_paths": [
            "entities[entity_id=binary_sensor.driveway_motion].state",
            "camera_activity[camera_entity_id=camera.driveway].last_activity",
            "camera_activity[camera_entity_id=camera.porch].last_activity",
            "entities[entity_id=alarm_control_panel.home].state",
        ],
    }
    multi_camera_motion = {
        "candidate_id": "motion_multi_cam",
        "title": "Outdoor motion with idle cameras",
        "summary": "Motion with no camera activity.",
        "evidence_paths": [
            "entities[entity_id=binary_sensor.driveway_motion].state",
            "camera_activity[camera_entity_id=camera.driveway].last_activity",
            "camera_activity[camera_entity_id=camera.porch].last_activity",
        ],
    }
    out = _run_card(
        {"language": "en"},
        [
            ("_inferRuleIdFromCandidate", [unknown_any_presence]),
            ("_inferRuleIdFromCandidate", [multi_camera_motion]),
        ],
    )
    assert out["results"] == [None, None]
