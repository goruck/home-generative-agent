# ruff: noqa: S101
"""Discovery accepts fenced JSON from Claude and Gemini, and nothing looser (#1114)."""

from __future__ import annotations

import json
import logging
import time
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
_TWO_CANDIDATES = json.dumps(
    {**_PAYLOAD, "candidates": [*_PAYLOAD["candidates"], *_PAYLOAD["candidates"]]},
    indent=2,
)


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
        pytest.param(f"```JSON{json.dumps(_PAYLOAD)}```", id="fenced-tag-no-space"),
        pytest.param(f"\n  ```json\n{_PRETTY}\n```  \n", id="fenced-padded"),
    ],
)
def test_loads_model_json_object_reads_the_object(text: str) -> None:
    """The reply is the object, bare or in one fence."""
    assert loads_model_json_object(text) == _PAYLOAD


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param("I could not find any anomalies.", id="prose-only"),
        pytest.param("[1, 2, 3]", id="array-only"),
        pytest.param(_PRETTY[: len(_PRETTY) // 2], id="truncated"),
        pytest.param('```json\n{"candidates": [', id="truncated-fenced"),
        # Cut off after one complete candidate: the candidate is not the reply
        # (#1114 review).
        pytest.param(_TWO_CANDIDATES[:-40], id="truncated-after-a-candidate"),
        pytest.param(
            "```json " + _TWO_CANDIDATES[:-40], id="truncated-fenced-after-a-candidate"
        ),
        # Text around the object is never searched: an object in prose may be
        # an example (a schema-complete {"candidates": []} would store an empty
        # cycle) or, in triage, a "suppress" the model did not mean (#1114
        # review).
        pytest.param(
            f"Here are [3] candidate ideas:\n\n{_PRETTY}\n\nLet me know.",
            id="prose-around",
        ),
        pytest.param(f"Sure! Here is the JSON:\n{_PRETTY}", id="sentence-first"),
        pytest.param(f"{_PRETTY}\nThese cover the UPS.", id="sentence-after"),
        pytest.param(f"Here it is:\n```json\n{_PRETTY}\n```", id="sentence-then-fence"),
        pytest.param(f"```json\n{_PRETTY}\n```\nDone.", id="fence-then-sentence"),
        pytest.param(
            f"```json {json.dumps(_PAYLOAD)} trailing note```",
            id="fenced-trailing-text",
        ),
        pytest.param(f"```json\n// my answer\n{_PRETTY}\n```", id="comment-in-fence"),
        pytest.param("```", id="lone-fence"),
        pytest.param("``````", id="empty-fence"),
        pytest.param(
            'If nothing is found I would return {"candidates": []}.\n'
            f"```json\n{_PRETTY}\n```",
            id="example-before-fence",
        ),
        pytest.param(
            f"```json {json.dumps(_PAYLOAD)} ``` Note: {{this}} is all.",
            id="fence-then-brace-prose",
        ),
        pytest.param(
            f"Example: ```json {{}}``` Mine: ```json {json.dumps(_PAYLOAD)}```",
            id="two-fences",
        ),
        pytest.param(
            f"Example: ```json {{}}``` Mine: ```json {_TWO_CANDIDATES[:-40]}",
            id="example-fence-then-truncated-fence",
        ),
        pytest.param(f"Example {{}}. Actual: {json.dumps(_PAYLOAD)}", id="two-objects"),
        pytest.param(json.dumps(_PAYLOAD) * 2, id="back-to-back"),
        # A reply that does not parse is cut off or broken; a fenced "{}" in
        # one of its strings is not the reply.
        pytest.param(
            '{"summary": "use ```{}``` here", "x": "cut', id="fence-in-string"
        ),
        # An array element is not the reply, even when prose brackets or a
        # quoted "]" would balance a bracket count.
        pytest.param(f"Answer: [{json.dumps(_PAYLOAD)}]", id="array-element-in-prose"),
        pytest.param(
            f'Step 1] then [{json.dumps(_PAYLOAD)}, {{"x": 1}}]',
            id="stray-bracket-then-array",
        ),
        pytest.param(f'["]", {json.dumps(_PAYLOAD)}]', id="quoted-bracket-array"),
        # An array of candidates is not the envelope, fenced or not.
        pytest.param(json.dumps(_PAYLOAD["candidates"]), id="candidate-array"),
        pytest.param(
            f"```json {json.dumps(_PAYLOAD['candidates'])} ```",
            id="candidate-array-fenced",
        ),
        pytest.param("{not json} " + json.dumps(_PAYLOAD), id="broken-brace-first"),
        # Deep nesting raises RecursionError and a huge integer a plain
        # ValueError inside the decoder; both are an unreadable reply.
        pytest.param('{"a": ' + "[" * 200_000 + "]" * 200_000 + "}", id="deep"),
        pytest.param('{"a": ' + "9" * 5_000 + "}", id="digit-limit"),
    ],
)
def test_loads_model_json_object_raises_without_an_object(text: str) -> None:
    """Anything but exactly one JSON object raises ValueError, never a guess."""
    with pytest.raises(ValueError, match="JSON"):
        loads_model_json_object(text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("```json " + "{" * 200_000, id="brace-flood-fenced"),
        pytest.param("{" * 200_000, id="brace-flood"),
        pytest.param("```" * 100_000, id="fence-flood"),
        pytest.param("```{" * 100_000, id="open-brace-fence-flood"),
        pytest.param("```{}" * 100_000, id="object-fence-flood"),
    ],
)
def test_loads_model_json_object_is_linear_on_garbage(text: str) -> None:
    """A degenerate reply fails fast; the parser runs on HA's event loop."""
    start = time.perf_counter()
    with pytest.raises(ValueError, match="JSON"):
        loads_model_json_object(text)
    # gstack-timing-ok: the old scan took seconds here (Codex measured 4.35 s
    # at 120k braces); a linear parse takes milliseconds, so 0.5 s has slack.
    assert time.perf_counter() - start < 0.5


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
        f"was not a single JSON object ({len(reply.strip())} chars)" in r.getMessage()
        for r in warnings
    )
    debug = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.DEBUG and "not a single JSON object:" in r.getMessage()
    ]
    assert len(debug) == 1
    assert "I'm sorry" in debug[0]
    # Capped, not the whole reply.
    assert len(debug[0]) < len(reply)


async def test_discovery_cycle_reports_a_truncated_reply_as_unparseable(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """A cut-off reply is reported as unparseable, not a schema failure."""
    caplog.set_level(logging.DEBUG, logger=_ENGINE)

    store = await _run_cycle(hass, "```json\n" + _TWO_CANDIDATES[:-40])

    assert store.appended == []
    messages = [r.getMessage() for r in caplog.records]
    assert any("was not a single JSON object (" in m for m in messages)
    assert not any("failed schema validation" in m for m in messages)


async def test_discovery_cycle_logs_reply_on_schema_failure(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """A JSON object that fails the schema logs its length and its start."""
    caplog.set_level(logging.DEBUG, logger=_ENGINE)
    reply = json.dumps({"candidates": [{"candidate_id": "x", "colour": "red"}]})

    store = await _run_cycle(hass, reply)

    assert store.appended == []
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(f"failed schema validation ({len(reply)} chars)" in m for m in warnings)
    debug = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.DEBUG and "failed schema validation:" in r.getMessage()
    ]
    assert len(debug) == 1
    assert '"colour": "red"' in debug[0]
