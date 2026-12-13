"""
OpenAI chat model that sends no reasoning items back to the Responses API.

GPT-6 and the other Responses-only models return their reasoning as reasoning
items, encrypted when ``store=False`` (OpenAI sends the encrypted copy whether
or not ``include`` asks for it), and langchain-openai replays every reasoning
item it finds in the history on the next turn.

The integration keeps a reply in langchain's ``v0`` output format, so a
history checkpointed on OpenAI still converts for an Ollama, Anthropic or
Gemini fallback. That format holds one reasoning item per message, and GPT-6
often returns several in one reply (four to eight on a multi-step tool task,
seen live 2026-11-11). Streaming concatenates their encrypted contents into
one string, and OpenAI rejects the replay with 400 ``invalid_encrypted_content``
on the next tool turn.

This subclass leaves reasoning items out of every Responses request, so the
model reasons afresh after each tool result, as it does on Chat Completions,
and drops them from the reply. The agent graph already checkpoints a reply as
its text and tool calls only (agent/graph.py ``_call_model``), so on that path
this is defence in depth: it holds for any caller that keeps the reply whole,
and for a later change that keeps ``additional_kwargs``. Replaying reasoning
needs langchain's ``responses/v1`` format, which keeps the items apart, the
graph to keep them, and a step that strips them before the history reaches a
non-OpenAI provider (TODOS.md).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langchain_openai import ChatOpenAI

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from langchain_core.outputs import ChatGenerationChunk, ChatResult

_REASONING_ITEM = "reasoning"
# Where langchain-openai's v0 output format puts a reply's reasoning item.
_REASONING_KWARG = "reasoning"


def drop_reasoning_items(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a Responses API payload without reasoning input items."""
    items = payload.get("input")
    if not isinstance(items, list):
        # A Chat Completions payload (``messages``) or a bare string input.
        return payload
    kept = [
        item
        for item in items
        if not (isinstance(item, dict) and item.get("type") == _REASONING_ITEM)
    ]
    if len(kept) == len(items):
        return payload
    return {**payload, "input": kept}


class StatelessReasoningChatOpenAI(ChatOpenAI):
    """``ChatOpenAI`` that never replays reasoning items on the Responses API."""

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        return drop_reasoning_items(payload)

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        for chunk in super()._stream(*args, **kwargs):
            chunk.message.additional_kwargs.pop(_REASONING_KWARG, None)
            yield chunk

    async def _astream(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        async for chunk in super()._astream(*args, **kwargs):
            chunk.message.additional_kwargs.pop(_REASONING_KWARG, None)
            yield chunk

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        return _without_reasoning(super()._generate(*args, **kwargs))

    async def _agenerate(self, *args: Any, **kwargs: Any) -> ChatResult:
        return _without_reasoning(await super()._agenerate(*args, **kwargs))


def _without_reasoning(result: ChatResult) -> ChatResult:
    for generation in result.generations:
        generation.message.additional_kwargs.pop(_REASONING_KWARG, None)
    return result


# Set on a streamed chunk whose server sent the model's reasoning in a field of
# its own (a reasoning parser), so the reply text carries none (#1019).
SEPARATED_REASONING_KWARG = "hga_reasoning_separated"
# In a model call's LangSmith metadata: HGA turned the model's thinking off.
THINKING_OFF_LS_PARAM = "hga_thinking_off"
# Where OpenAI-compatible servers put separated reasoning in a stream delta:
# vLLM and llama.cpp use reasoning_content, OpenRouter and Ollama's /v1 use
# reasoning.
_DELTA_REASONING_KEYS = ("reasoning_content", "reasoning")


class CompatibleChatOpenAI(ChatOpenAI):
    """
    ``ChatOpenAI`` for an OpenAI-compatible server, telling the stream about reasoning.

    langchain-openai drops a delta's separated reasoning, so the conversation
    stream could not tell a server with a reasoning parser from one without.
    A model whose template opens ``<think>`` in the prompt is held until its
    ``</think>`` (#1019); these two signals lift that hold where no tag can
    come: a chunk is marked when its server sent reasoning on its own, and
    the call's metadata says when HGA turned thinking off.
    """

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        params = super()._get_ls_params(stop=stop, **kwargs)
        invocation = self._get_invocation_params(stop=stop, **kwargs)
        template_kwargs = (invocation.get("extra_body") or {}).get(
            "chat_template_kwargs"
        ) or {}
        if (
            invocation.get("reasoning_effort") == "none"
            or template_kwargs.get("enable_thinking") is False
        ):
            params[THINKING_OFF_LS_PARAM] = True  # type: ignore[typeddict-unknown-key]
        return params

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        generation_chunk = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        choices = chunk.get("choices") or []
        delta = (choices[0].get("delta") if choices else None) or {}
        if generation_chunk is not None and any(
            delta.get(key) for key in _DELTA_REASONING_KEYS
        ):
            # A flag, not the text: the reply is checkpointed, and
            # langchain-openai never sends an unknown kwarg back.
            generation_chunk.message.additional_kwargs[SEPARATED_REASONING_KWARG] = True
        return generation_chunk
