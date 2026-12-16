# ruff: noqa: S101
"""
Sentinel's short calls end a runaway Ollama reply early (#1065).

An Ollama model that reasons although reasoning is off can write thousands of
tokens before a two-sentence answer, and held the GPU until the call timed
out. Explanation and triage calls now carry a reply limit on an Ollama model
with reasoning off; discovery, other providers and reasoning-on models do not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from custom_components.home_generative_agent.const import (
    SENTINEL_EXPLAIN_NUM_PREDICT,
    SENTINEL_TRIAGE_NUM_PREDICT,
)
from custom_components.home_generative_agent.core.fallback import FallbackChatModel
from custom_components.home_generative_agent.core.utils import (
    reply_cut_at_output_limit,
    reset_reasoning_despite_off_warnings,
    run_sentinel_model_call,
    with_sentinel_output_limit,
)
from custom_components.home_generative_agent.explain.llm_explain import LLMExplainer
from custom_components.home_generative_agent.sentinel.models import AnomalyFinding
from custom_components.home_generative_agent.sentinel.triage import (
    SentinelTriageService,
)

if TYPE_CHECKING:
    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
    )

_MESSAGES = [HumanMessage(content="Explain this finding.")]


@pytest.fixture(autouse=True)
def _fresh_warnings() -> None:
    reset_reasoning_despite_off_warnings()


def _member(
    seen: list[dict[str, Any]],
    configurable: dict[str, Any],
    *,
    reply: str = "A door is open.",
    metadata: dict[str, Any] | None = None,
) -> Any:
    """One provider as __init__ binds it; records the values each call ran with."""

    def _answer(_messages: Any, config: RunnableConfig) -> AIMessage:
        seen.append(dict(config.get("configurable") or {}))
        return AIMessage(
            content=reply,
            response_metadata={"model": configurable.get("model"), **(metadata or {})},
        )

    return RunnableLambda(_answer).with_config(config={"configurable": configurable})


def _ollama(**extra: Any) -> dict[str, Any]:
    return {"model": "qwen3:4b", "num_predict": None, "num_ctx": 8192, **extra}


def _chain(*members: Any) -> FallbackChatModel:
    return FallbackChatModel(
        [(member, "edge", f"p{index}") for index, member in enumerate(members)]
    )


async def _call(model: Any, *, output_limit: int | None) -> Any:
    return await run_sentinel_model_call(
        model,
        _MESSAGES,
        deployment="cloud",
        category="explain",
        admission_timeout_s=1.0,
        call_timeout_s=5.0,
        output_limit=output_limit,
    )


@pytest.mark.parametrize("extra", [{"reasoning": False}, {}])
async def test_ollama_member_with_reasoning_off_gets_the_limit(
    extra: dict[str, Any],
) -> None:
    seen: list[dict[str, Any]] = []
    await _call(_chain(_member(seen, _ollama(**extra))), output_limit=300)
    assert seen[0]["num_predict"] == 300
    # The member's own settings survive the per-call bind.
    assert seen[0]["model"] == "qwen3:4b"
    assert seen[0]["num_ctx"] == 8192


@pytest.mark.parametrize("reasoning", [True, "low"])
async def test_reasoning_on_member_keeps_the_server_default(reasoning: Any) -> None:
    seen: list[dict[str, Any]] = []
    await _call(_chain(_member(seen, _ollama(reasoning=reasoning))), output_limit=300)
    assert seen[0]["num_predict"] is None


async def test_gpt_oss_keeps_the_server_default() -> None:
    """gpt-oss reasons whatever the setting says, and that counts as output."""
    seen: list[dict[str, Any]] = []
    member = _member(seen, _ollama(model="gpt-oss:latest", reasoning=False))
    await _call(_chain(member), output_limit=300)
    assert seen[0]["num_predict"] is None


async def test_other_provider_gets_no_output_key() -> None:
    seen: list[dict[str, Any]] = []
    cloud = _member(seen, {"model": "claude-haiku-4-5-20251001", "temperature": 0.2})
    await _call(_chain(cloud), output_limit=300)
    assert "num_predict" not in seen[0]
    assert "max_tokens" not in seen[0]


async def test_each_chain_member_is_judged_on_its_own() -> None:
    seen: list[dict[str, Any]] = []
    limited = with_sentinel_output_limit(
        _chain(
            _member(seen, _ollama(reasoning=False)),
            _member(seen, _ollama(model="qwen3.8", reasoning=True)),
            _member(seen, {"model": "gpt-6-luna"}),
        ),
        "edge",
        200,
    )
    bound = [member.config["configurable"] for member, *_ in limited.chain]
    assert bound[0]["num_predict"] == 200
    assert bound[1]["num_predict"] is None
    assert "num_predict" not in bound[2]


async def test_no_limit_leaves_the_model_untouched() -> None:
    seen: list[dict[str, Any]] = []
    model = _chain(_member(seen, _ollama(reasoning=False)))
    assert with_sentinel_output_limit(model, "edge", None) is model
    await _call(model, output_limit=None)
    assert seen[0]["num_predict"] is None


def test_model_with_no_bound_config_is_returned_as_is() -> None:
    model = MagicMock(spec=["invoke"])
    assert with_sentinel_output_limit(model, "edge", 300) is model


async def test_limit_does_not_leak_into_the_shared_model() -> None:
    """The limit binds a copy: discovery runs on the same model object."""
    seen: list[dict[str, Any]] = []
    model = _chain(_member(seen, _ollama(reasoning=False)))
    await _call(model, output_limit=300)
    await _call(model, output_limit=None)
    assert [call["num_predict"] for call in seen] == [300, None]


async def test_cut_reply_inside_reasoning_still_names_the_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A reply the limit cut inside its reasoning has no closing tag."""
    seen: list[dict[str, Any]] = []
    model = _chain(
        _member(
            seen,
            _ollama(reasoning=False),
            reply="<think>The user wants an explanation. Let me",
            metadata={"done_reason": "length"},
        )
    )
    await _call(model, output_limit=300)
    assert "qwen3:4b reasoned in a Sentinel explain reply" in caplog.text


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"done_reason": "length"}, True),
        ({"finish_reason": "length"}, True),
        ({"finish_reason": "max_tokens"}, True),
        ({"finish_reason": "MAX_TOKENS"}, True),
        ({"stop_reason": "max_tokens"}, True),
        ({"stop_reason": "end_turn"}, False),
        (
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
            True,
        ),
        ({"status": "incomplete", "incomplete_details": None}, False),
        ({"status": "completed"}, False),
        ({"done_reason": "stop"}, False),
        ({}, False),
        (None, False),
    ],
)
def test_reply_cut_at_output_limit(metadata: Any, expected: bool) -> None:  # noqa: FBT001
    result = MagicMock()
    result.response_metadata = metadata
    assert reply_cut_at_output_limit(result) is expected


def _finding() -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id="a1",
        type="open_entry_while_away",
        severity="high",
        confidence=0.9,
        triggering_entities=["binary_sensor.front_door"],
        evidence={"entity_id": "binary_sensor.front_door"},
        suggested_actions=["close_entry"],
        is_sensitive=False,
    )


async def test_explanation_call_carries_the_explain_limit() -> None:
    seen: list[dict[str, Any]] = []
    explainer = LLMExplainer(
        _chain(_member(seen, _ollama(reasoning=False))), deployment="cloud"
    )
    assert await explainer.async_explain(_finding()) == "A door is open."
    assert seen[0]["num_predict"] == SENTINEL_EXPLAIN_NUM_PREDICT


async def test_explanation_cut_short_is_not_shown() -> None:
    """A reply that ran out of output would read as a sentence that stops."""
    seen: list[dict[str, Any]] = []
    model = _chain(
        _member(
            seen,
            _ollama(reasoning=False),
            reply="Dveře jsou otevřené a nikdo",
            metadata={"done_reason": "length"},
        )
    )
    explainer = LLMExplainer(model, deployment="cloud", response_language="Czech")
    assert await explainer.async_explain(_finding()) is None


def _snapshot() -> FullStateSnapshot:
    return cast(
        "FullStateSnapshot",
        {
            "schema_version": 1,
            "generated_at": "2025-01-01T00:00:00+00:00",
            "entities": [],
            "camera_activity": [],
            "derived": {
                "now": "2025-01-01T10:00:00+00:00",
                "timezone": "UTC",
                "is_night": False,
                "anyone_home": False,
                "people_home": [],
                "people_away": [],
                "last_motion_by_area": {},
            },
        },
    )


async def test_triage_call_carries_the_triage_limit() -> None:
    seen: list[dict[str, Any]] = []
    reply = (
        '{"decision": "suppress", "reason_code": "routine", '
        '"triage_confidence": 0.9, "summary": "Routine."}'
    )
    svc = SentinelTriageService(
        _chain(_member(seen, _ollama(reasoning=False), reply=reply)),
        deployment="cloud",
    )
    decision = await svc.triage(_finding(), _snapshot())
    assert decision.decision == "suppress"
    assert seen[0]["num_predict"] == SENTINEL_TRIAGE_NUM_PREDICT


async def test_triage_reply_cut_short_fails_open() -> None:
    seen: list[dict[str, Any]] = []
    svc = SentinelTriageService(
        _chain(
            _member(
                seen,
                _ollama(reasoning=False),
                reply='<think>Let me weigh this. {"decision": "suppress"',
                metadata={"done_reason": "length"},
            )
        ),
        deployment="cloud",
    )
    decision = await svc.triage(_finding(), _snapshot())
    assert decision.decision == "notify"
