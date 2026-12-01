# ruff: noqa: S101
"""Discovery accepts fenced or prefaced JSON from Claude and Gemini (#1114)."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import pytest

from custom_components.home_generative_agent.core.utils import (
    loads_model_json_object,
)
from custom_components.home_generative_agent.sentinel.discovery_engine import (
    SentinelDiscoveryEngine,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

_ENGINE = "custom_components.home_generative_agent.sentinel.discovery_engine"

_PAYLOAD: dict[str, Any] = {
    "schema_version": 1,
    "generated_at": "2026-12-01T00:00:00Z",
    "model": "claude-haiku-5-5",
    "candidates": [
        {
            "candidate_id": "ups_power_spike",
            "title": "UPS power spike",
            "summary": "UPS power draw well above its normal level.",
            "evidence_paths": [
                "entities[entity_ids contains sensor.apc_ups_power].state"
            ],
            "pattern": "deviation from normal",
            "confidence_hint": 0.6,
        }
    ],
}
_PRETTY = json.dumps(_PAYLOAD, indent=2)


# ---------------------------------------------------------------------------
# loads_model_json_object
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(json.dumps(_PAYLOAD), id="bare"),
        pytest.param(f"```json\n{_PRETTY}\n```", id="fenced"),
        pytest.param(f"```\n{_PRETTY}\n```", id="fenced-no-language"),
        # extract_final folds whitespace, so a fence reaches the parser on one
        # line.
        pytest.param(f"```json {json.dumps(_PAYLOAD)} ```", id="fenced-one-line"),
        pytest.param(
            f"Here are [3] candidate ideas:\n\n{_PRETTY}\n\nLet me know.",
            id="prose-around",
        ),
        pytest.param("{not json} " + json.dumps(_PAYLOAD), id="broken-brace-first"),
    ],
)
def test_loads_model_json_object_finds_the_object(text: str) -> None:
    """Fences, prose and a stray bracket around the object are skipped."""
    assert loads_model_json_object(text) == _PAYLOAD


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param("I could not find any anomalies.", id="prose-only"),
        pytest.param("[1, 2, 3]", id="array-only"),
        pytest.param(_PRETTY[: len(_PRETTY) // 2], id="truncated"),
        pytest.param('```json\n{"candidates": [', id="truncated-fenced"),
    ],
)
def test_loads_model_json_object_raises_without_an_object(text: str) -> None:
    """No complete object raises ValueError instead of returning a non-dict."""
    with pytest.raises(ValueError, match="JSON"):
        loads_model_json_object(text)


# ---------------------------------------------------------------------------
# Full discovery cycle
# ---------------------------------------------------------------------------


class _Store:
    def __init__(self) -> None:
        self.appended: list[dict[str, Any]] = []

    async def async_get_latest(self, _limit: int) -> list[dict[str, Any]]:
        return []

    async def async_append(self, payload: Any) -> None:
        self.appended.append(payload)


async def _run_cycle(hass: HomeAssistant, content: Any) -> _Store:
    store = _Store()
    engine = SentinelDiscoveryEngine(
        hass=hass,
        options={},
        model=SimpleNamespace(model="claude-haiku-5-5"),
        store=store,  # type: ignore[arg-type]
    )
    with (
        patch.object(
            engine,
            "_existing_semantic_context",
            new_callable=AsyncMock,
            return_value=(set(), set(), set()),
        ),
        patch(
            f"{_ENGINE}.async_build_full_state_snapshot",
            new_callable=AsyncMock,
            return_value={
                "entities": [],
                "camera_activity": [],
                "derived": {"is_night": False, "now": "2026-12-01T00:00:00Z"},
                "generated_at": "2026-12-01T00:00:00Z",
            },
        ),
        patch(
            f"{_ENGINE}.run_sentinel_model_call",
            new_callable=AsyncMock,
            return_value=SimpleNamespace(content=content),
        ),
    ):
        await engine._run_once()
    return store


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(f"```json\n{_PRETTY}\n```", id="fenced-string"),
        # Anthropic content blocks, with a thinking block first.
        pytest.param(
            [
                {"type": "thinking", "thinking": "Look at the UPS."},
                {"type": "text", "text": f"```json\n{_PRETTY}\n```"},
            ],
            id="anthropic-blocks",
        ),
        pytest.param(f"Sure! Here is the JSON:\n{_PRETTY}", id="prose-first"),
    ],
)
async def test_discovery_cycle_accepts_wrapped_json(
    hass: HomeAssistant, content: Any
) -> None:
    """A fenced or prefaced reply produces a discovery record (#1114)."""
    store = await _run_cycle(hass, content)

    assert len(store.appended) == 1
    record = store.appended[0]
    generated = [*record["candidates"], *record["filtered_candidates"]]
    assert [c["candidate_id"] for c in generated] == ["ups_power_spike"]


async def test_discovery_cycle_logs_unparseable_reply(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """An unparseable reply logs its length, and its start at debug level."""
    reply = "I'm sorry, I can't produce candidates for this home. " * 20
    caplog.set_level(logging.DEBUG, logger=_ENGINE)

    store = await _run_cycle(hass, reply)

    assert store.appended == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        f"not valid JSON ({len(reply.strip())} chars)" in r.getMessage()
        for r in warnings
    )
    debug = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.DEBUG and "not valid JSON:" in r.getMessage()
    ]
    assert len(debug) == 1
    assert "I'm sorry" in debug[0]
    # Capped, not the whole reply.
    assert len(debug[0]) < len(reply)
