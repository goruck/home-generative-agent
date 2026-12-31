# ruff: noqa: S101
"""
Whole conversation turns: the handler, the real agent graph, a real ChatLog.

The other conversation tests call one function at a time with stand-ins around
it. These run `HGAConversationEntity._async_handle_message` on a Home Assistant
test instance with the compiled agent graph, an in-memory store and
checkpointer, and a scripted chat model in place of a provider. Home
Assistant's own ChatLog collects the reply.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
import voluptuous as vol
from homeassistant.components import conversation
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import llm
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from custom_components.home_generative_agent import conversation as hga_conversation
from custom_components.home_generative_agent.const import (
    CONF_CRITICAL_ACTION_PIN_ENABLED,
    CONF_CRITICAL_ACTION_PIN_HASH,
    CONF_CRITICAL_ACTION_PIN_SALT,
    CONF_SCHEMA_FIRST_YAML,
    SUBENTRY_TYPE_MODEL_PROVIDER,
)
from custom_components.home_generative_agent.conversation import HGAConversationEntity
from custom_components.home_generative_agent.core.runtime import HGAData
from custom_components.home_generative_agent.core.utils import hash_pin

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

API_ID = llm.LLM_API_ASSIST
AGENT_ID = "conversation.hga"
PIN = "4321"

# The module the integration imported may be another test file's import stub
# when that file is run first on its own; these tests need the real one.
pytestmark = pytest.mark.skipif(
    not hasattr(hga_conversation.conversation, "ChatLog"),
    reason="conversation.py was imported against a stubbed Home Assistant",
)


class _ScriptedChatModel(BaseChatModel):
    """A chat model that replies with the next scripted message, streamed by word."""

    script: list[AIMessage]
    seen: list[list[BaseMessage]] = []  # noqa: RUF012
    bound: list[list[str]] = []  # noqa: RUF012
    streamed: list[bool] = []  # noqa: RUF012

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **_kwargs: Any) -> _ScriptedChatModel:
        self.bound.append(
            [t["function"]["name"] if isinstance(t, dict) else t.name for t in tools]
        )
        return self

    def _next(self, messages: list[BaseMessage]) -> AIMessage:
        self.seen.append(list(messages))
        assert self.script, "the model was called more often than scripted"
        return self.script.pop(0)

    def _generate(
        self, messages: list[BaseMessage], *_args: Any, **_kwargs: Any
    ) -> ChatResult:
        self.streamed.append(False)
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    async def _astream(
        self, messages: list[BaseMessage], *_args: Any, **_kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        self.streamed.append(True)
        reply = self._next(messages)
        text = cast("str", reply.content)
        pieces = [w if i == 0 else f" {w}" for i, w in enumerate(text.split(" "))]
        for piece in pieces if text else []:
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
        if reply.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": call["name"],
                            "args": json.dumps(call["args"]),
                            "id": call["id"],
                            "index": index,
                            "type": "tool_call_chunk",
                        }
                        for index, call in enumerate(reply.tool_calls)
                    ],
                )
            )


def _model(*script: AIMessage) -> _ScriptedChatModel:
    return _ScriptedChatModel(script=list(script), seen=[], bound=[], streamed=[])


class _HouseTool(llm.Tool):
    """An Assist-shaped tool that records its calls."""

    parameters = vol.Schema({vol.Optional("name"): str, vol.Optional("domain"): [str]})

    def __init__(self, name: str, description: str, calls: list[Any]) -> None:
        self.name = name
        self.description = description
        self._calls = calls

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> Any:
        self._calls.append((self.name, dict(tool_input.tool_args)))
        return {"success": True}


class _HouseAPI(llm.API):
    """An LLM API offering the on and off tools."""

    def __init__(self, hass: HomeAssistant, calls: list[Any]) -> None:
        super().__init__(hass=hass, id=API_ID, name="Test house")
        self._calls = calls

    async def async_get_api_instance(
        self, llm_context: llm.LLMContext
    ) -> llm.APIInstance:
        return llm.APIInstance(
            api=self,
            api_prompt="Control the test house with the tools.",
            llm_context=llm_context,
            tools=[
                _HouseTool("HassTurnOn", "Turns on a device or entity", self._calls),
                _HouseTool("HassTurnOff", "Turns off a device or entity", self._calls),
            ],
        )


class _House:
    """One entry's entity, model and stores, and the turns sent to it."""

    def __init__(
        self,
        hass: HomeAssistant,
        model: _ScriptedChatModel,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.hass = hass
        self.model = model
        self.calls: list[Any] = []
        llm.async_register_api(hass, _HouseAPI(hass, self.calls))
        self.runtime_data = HGAData(
            options={CONF_LLM_HASS_API: [API_ID], **(options or {})},
            chat_model=model,
            chat_model_options={},
            vision_model=None,
            summarization_model=model,
            pool=None,
            store=InMemoryStore(),
            checkpointer=MemorySaver(),
            video_analyzer=MagicMock(),
            face_api_url="",
            face_recognition=False,
            person_gallery=None,
            pending_actions={},
            suppression=None,
            sentinel=None,
            notifier=None,
            action_handler=None,
            audit_store=None,
            explainer=None,
            discovery_store=None,
            discovery_engine=None,
            proposal_store=None,
            rule_registry=None,
        )
        entry = SimpleNamespace(
            entry_id="entry1",
            title="Home Generative Agent",
            runtime_data=self.runtime_data,
            options=self.runtime_data.options,
            subentries={},
        )
        self.entity = HGAConversationEntity(cast("Any", entry))
        self.entity.hass = hass
        self.entity.entity_id = AGENT_ID
        self.deltas: list[dict[str, Any]] = []
        self.chat_log = conversation.ChatLog(
            hass, "conv1", delta_listener=lambda _log, delta: self.deltas.append(delta)
        )

    async def say(self, text: str) -> conversation.ConversationResult:
        """Send one user message and return the handler's result."""
        user_input = conversation.ConversationInput(
            text=text,
            context=Context(),
            conversation_id="conv1",
            device_id=None,
            satellite_id=None,
            language="en",
            agent_id=AGENT_ID,
        )
        self.chat_log.async_add_user_content(conversation.UserContent(content=text))
        # HA 2027.1 also reports the user message; keep only what the reply streams.
        self.deltas.clear()
        return await self.entity._async_handle_message(user_input, self.chat_log)

    def spoken(self, result: conversation.ConversationResult) -> str:
        return result.response.speech["plain"]["speech"]


def _call(tool: str, call_id: str, /, **args: Any) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": tool, "args": args, "id": call_id, "type": "tool_call"}],
    )


def _pin_options() -> dict[str, Any]:
    hashed, salt = hash_pin(PIN)
    return {
        CONF_CRITICAL_ACTION_PIN_ENABLED: True,
        CONF_CRITICAL_ACTION_PIN_HASH: hashed,
        CONF_CRITICAL_ACTION_PIN_SALT: salt,
    }


async def test_a_text_only_turn_streams_into_the_chat_log(hass: HomeAssistant) -> None:
    house = _House(hass, _model(AIMessage(content="It is a quiet evening.")))

    result = await house.say("How is the house?")

    assert house.spoken(result) == "It is a quiet evening."
    assert house.model.streamed == [True]
    # The reply reached the chat log piece by piece, not as one block.
    assert house.deltas == [
        {"role": "assistant"},
        {"content": "It"},
        {"content": " is"},
        {"content": " a"},
        {"content": " quiet"},
        {"content": " evening."},
    ]
    last = house.chat_log.content[-1]
    assert isinstance(last, conversation.AssistantContent)
    assert last.agent_id == AGENT_ID
    assert last.content == "It is a quiet evening."
    assert house.calls == []


async def test_tool_calls_run_and_the_next_turn_reads_the_thread(
    hass: HomeAssistant,
) -> None:
    hass.states.async_set("light.hall", "off", {"friendly_name": "Hall light"})
    house = _House(
        hass,
        _model(
            _call("HassTurnOn", "c1", name="Hall light", domain=["light"]),
            AIMessage(content="The hall light is on."),
            _call("HassTurnOff", "c2", name="Hall light", domain=["light"]),
            AIMessage(content="And off again."),
        ),
    )

    first = await house.say("Turn on the hall light")
    first_log = list(house.chat_log.content)
    second = await house.say("Now turn it off")

    assert house.spoken(first) == "The hall light is on."
    assert house.spoken(second) == "And off again."
    assert house.calls == [
        ("HassTurnOn", {"name": "Hall light", "domain": ["light"]}),
        ("HassTurnOff", {"name": "Hall light", "domain": ["light"]}),
    ]
    # The house's tools were offered to the model under their own names.
    assert {"HassTurnOn", "HassTurnOff"} <= set(house.model.bound[0])
    # The chat log holds the call, its result and the answer, in that order.
    call, result, answer = first_log[-3:]
    assert isinstance(call, conversation.AssistantContent)
    assert [(c.tool_name, c.id) for c in call.tool_calls or []] == [
        ("HassTurnOn", "c1")
    ]
    assert isinstance(result, conversation.ToolResultContent)
    assert result.tool_call_id == "c1"
    assert isinstance(answer, conversation.AssistantContent)
    assert answer.content == "The hall light is on."
    # The second turn's model call read the first turn from the checkpoint.
    second_turn = house.model.seen[2]
    assert [type(m).__name__ for m in second_turn] == [
        "SystemMessage",
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "AIMessage",
        "HumanMessage",
    ]
    assert second_turn[-2].content == "The hall light is on."
    assert second_turn[-1].content == "Now turn it off"


async def test_a_held_unlock_runs_after_the_pin_reply(hass: HomeAssistant) -> None:
    hass.states.async_set("lock.front_door", "locked", {"friendly_name": "Front Door"})
    unlock = {"name": "Front Door", "domain": ["lock"]}
    house = _House(
        hass,
        _model(
            _call("HassTurnOff", "c1", **unlock),
            AIMessage(content="I need your PIN for that."),
            # Without an id: the conversation's only held action.
            _call("confirm_sensitive_action", "c2", action_id="", pin=PIN),
            AIMessage(content="The front door is unlocked."),
        ),
        _pin_options(),
    )

    asked = await house.say("Unlock the front door")

    # Held, not run; the reply names the action in fixed words.
    assert house.calls == []
    assert house.spoken(asked) == (
        'Your PIN will confirm: unlock "Front Door".\n\n'
        "I need your PIN for that. What is your PIN?"
    )
    (held,) = house.runtime_data.pending_actions.values()
    assert held["tool_name"] == "HassTurnOff"
    assert held["disclosed"] is True

    done = await house.say(PIN)

    assert [name for name, _args in house.calls] == ["HassTurnOff"]
    assert house.calls[0][1]["name"] == "Front Door"
    assert house.runtime_data.pending_actions == {}
    assert house.spoken(done) == (
        'PIN accepted: unlock "Front Door".\n\nThe front door is unlocked.'
    )
    assert house.model.script == []
    # The PIN tool was offered in the reply turn only.
    assert "confirm_sensitive_action" not in house.model.bound[0]
    assert "confirm_sensitive_action" in house.model.bound[-1]


async def test_a_wrong_pin_runs_nothing_and_keeps_the_prompt(
    hass: HomeAssistant,
) -> None:
    hass.states.async_set("lock.front_door", "locked", {"friendly_name": "Front Door"})
    house = _House(
        hass,
        _model(
            _call("HassTurnOff", "c1", name="Front Door", domain=["lock"]),
            AIMessage(content="I need your PIN for that."),
            _call("confirm_sensitive_action", "c2", action_id="", pin="0000"),
            AIMessage(content="That PIN was not right."),
        ),
        _pin_options(),
    )

    await house.say("Unlock the front door")
    refused = await house.say("0000")

    assert house.calls == []
    (held,) = house.runtime_data.pending_actions.values()
    assert held["attempts"] == 1
    assert house.spoken(refused).startswith(
        'That PIN was incorrect. Your PIN will confirm: unlock "Front Door".'
    )


async def test_schema_first_yaml_answers_without_streaming(hass: HomeAssistant) -> None:
    house = _House(
        hass,
        _model(AIMessage(content="It is a quiet evening.")),
        {CONF_SCHEMA_FIRST_YAML: True},
    )

    result = await house.say("How is the house?")

    assert house.spoken(result) == "It is a quiet evening."
    # One whole reply from the non-streaming path: no deltas reached the log.
    assert house.model.streamed == [False]
    assert house.deltas == []
    last = house.chat_log.content[-1]
    assert isinstance(last, conversation.AssistantContent)
    assert last.agent_id == AGENT_ID


@pytest.mark.parametrize(
    ("providers", "held", "said"),
    [
        (0, {}, "isn't configured with a model provider"),
        (1, {}, "Choose one for it in the Home Generative Agent settings."),
        (1, {"chat": object()}, "Repairs page has the details."),
    ],
)
async def test_a_stopped_conversation_feature_says_what_to_do(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    providers: int,
    held: dict[str, object],
    said: str,
) -> None:
    """With no provider to run on, "try again" would never help (#1216)."""
    house = _House(hass, _model())
    house.runtime_data.chat_has_provider = False
    cast("Any", house.entity.entry).subentries = {
        str(n): SimpleNamespace(subentry_type=SUBENTRY_TYPE_MODEL_PROVIDER)
        for n in range(providers)
    }
    monkeypatch.setattr(hga_conversation, "held_local_features", lambda _entry: held)

    ack = AsyncMock(return_value=None)
    monkeypatch.setattr(house.entity, "_async_speak_turn_start_ack", ack)

    result = await house.say("How is the house?")

    # A pipeline that streamed the acknowledgement would not speak this.
    ack.assert_not_awaited()

    assert said in house.spoken(result)
    assert "try again" not in house.spoken(result)
    assert ("Repairs" in house.spoken(result)) is bool(held)
