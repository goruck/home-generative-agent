# ruff: noqa: S101
"""CompatibleChatOpenAI tells the conversation stream about reasoning (#1019)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from langchain_core.runnables import ConfigurableField
from pydantic import SecretStr

from custom_components.home_generative_agent.core.openai_client import (
    SEPARATED_REASONING_KWARG,
    THINKING_OFF_LS_PARAM,
    CompatibleChatOpenAI,
)
from custom_components.home_generative_agent.core.utils import (
    thinking_configurable,
)


def _server(*deltas: dict[str, Any]) -> httpx.AsyncClient:
    """Return a client whose server streams one chunk per delta."""

    def _handler(_request: httpx.Request) -> httpx.Response:
        body = "".join(
            "data: "
            + json.dumps(
                {
                    "id": "x",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "m",
                    "choices": [{"index": 0, "delta": d, "finish_reason": None}],
                }
            )
            + "\n\n"
            for d in deltas
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(body + "data: [DONE]\n\n").encode(),
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(_handler))


def _model(client: httpx.AsyncClient) -> Any:
    return CompatibleChatOpenAI(
        model="Qwen/QwQ-32B",
        base_url="http://server/v1",
        api_key=SecretStr("k"),
        streaming=True,
        http_async_client=client,
    ).configurable_fields(
        model_name=ConfigurableField(id="model_name"),
        reasoning_effort=ConfigurableField(id="reasoning_effort"),
        extra_body=ConfigurableField(id="extra_body"),
    )


@pytest.mark.parametrize("key", ["reasoning_content", "reasoning"])
@pytest.mark.asyncio
async def test_a_chunk_with_separated_reasoning_is_marked(key: str) -> None:
    """VLLM and llama.cpp send reasoning_content, OpenRouter and Ollama reasoning."""
    model = _model(_server({key: "Thinking."}, {"content": "Hi."}))

    marks = [
        event["data"]["chunk"].additional_kwargs.get(SEPARATED_REASONING_KWARG)
        async for event in model.astream_events("hi", version="v2")
        if event["event"] == "on_chat_model_stream"
    ]

    assert marks[:2] == [True, None]


@pytest.mark.parametrize(("reasoning", "off"), [(False, True), (True, None)])
@pytest.mark.asyncio
async def test_the_call_says_when_hga_turned_thinking_off(
    reasoning: bool,  # noqa: FBT001
    off: bool | None,  # noqa: FBT001
) -> None:
    """Read from the same settings HGA sends the server."""
    configurable = thinking_configurable(
        provider_type="openai_compatible", reasoning=reasoning
    )
    model = _model(_server({"content": "Hi."})).with_config(configurable=configurable)

    starts = [
        event["metadata"]
        async for event in model.astream_events("hi", version="v2")
        if event["event"] == "on_chat_model_start"
    ]

    assert starts[0].get(THINKING_OFF_LS_PARAM) is off
    assert starts[0]["ls_model_name"] == "Qwen/QwQ-32B"
