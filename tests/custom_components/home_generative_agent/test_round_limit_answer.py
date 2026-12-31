# ruff: noqa: S101
"""At the tool-round limit, a turn of lookups is answered from them (#1277)."""

from __future__ import annotations

import asyncio
import json
import types
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest
from homeassistant.exceptions import HomeAssistantError
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from custom_components.home_generative_agent.agent import graph as graph_module
from custom_components.home_generative_agent.agent.automation_targets import (
    AUTOMATION_REFUSAL_PREFIX,
)
from custom_components.home_generative_agent.agent.graph import (
    _is_lookup_call,
    _tool_loop_guard,
)
from custom_components.home_generative_agent.agent.helpers import (
    register_pending_action,
    start_pin_turn,
)
from custom_components.home_generative_agent.conversation import (
    _stream_langgraph_to_ha,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

APOLOGY = "I wasn't able to complete this request"
QUESTION = "What are today's top news headlines?"
ANSWER = "Two stories lead today:\n\n- A storm.\n- An election."


class _Model(BaseChatModel):
    """Plays scripted replies, streaming their text; records each input."""

    replies: list[Any]
    seen: list[Any] = []  # noqa: RUF012
    bound: list[bool] = []  # noqa: RUF012
    has_tools: bool = False

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **_kwargs: Any) -> Any:
        assert tools
        return self.model_copy(update={"has_tools": True})

    def _next(self, messages: Any) -> AIMessage:
        self.seen.append(messages)
        self.bound.append(self.has_tools)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def _generate(self, messages: Any, *_args: Any, **_kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    async def _astream(
        self, messages: Any, *_args: Any, **_kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        reply = self._next(messages)
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=reply.content,
                tool_calls=reply.tool_calls,
                usage_metadata=reply.usage_metadata,
            )
        )


def _model(*replies: Any) -> _Model:
    return _Model(replies=list(replies), seen=[], bound=[])


def _hass() -> Any:
    async def _run(func: Any, *args: Any) -> Any:
        return func(*args)

    return types.SimpleNamespace(
        async_add_executor_job=_run,
        states=types.SimpleNamespace(get=lambda _entity_id: None),
    )


def _config(model: Any, **extra: Any) -> Any:
    return {
        "configurable": {
            "chat_model": model,
            "hass": _hass(),
            "options": {},
            "prompt": "You are a home agent.",
            "user_id": "u1",
            **extra,
        }
    }


def _calls(*names: str, prefix: str = "c") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": {"query": f"{name} q"}, "id": f"{prefix}{index}"}
            for index, name in enumerate(names)
        ],
    )


def _result(
    name: str, content: str = '{"results": ["A storm"]}', **kwargs: Any
) -> ToolMessage:
    return ToolMessage(content=content, name=name, tool_call_id="c0", **kwargs)


def _turn(*messages: Any, question: Any = QUESTION) -> Any:
    return {
        "messages": [HumanMessage(content=question), *messages],
        "summary": "",
        "selected_tools": [],
        "tool_routing_map": {},
        "action_rounds": 3,
    }


def _searches(cut_off: str = "search_web") -> Any:
    return _turn(
        _calls("search_web"),
        _result("search_web"),
        _calls("search_web"),
        _result("search_web", '{"results": ["An election"]}'),
        _calls(cut_off, prefix="cut"),
    )


async def test_lookups_are_answered_at_the_limit() -> None:
    usage = {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
    model = _model(AIMessage(content=ANSWER, usage_metadata=cast("Any", usage)))

    result = await _tool_loop_guard(_searches(), _config(model))

    not_run, reply = result["messages"]
    assert isinstance(not_run, ToolMessage)
    assert (not_run.tool_call_id, not_run.status) == ("cut0", "error")
    assert reply.content == ANSWER
    assert not reply.tool_calls
    assert result["chat_model_usage_metadata"]["total_tokens"] == 10
    assert model.bound == [False]


async def test_the_final_call_gets_the_results_and_no_tool_messages() -> None:
    model = _model(AIMessage(content=ANSWER))
    state = _searches()
    state["messages"] = [
        HumanMessage(content="Is the lamp on?"),
        _calls("GetLiveContext"),
        _result("GetLiveContext", "old lamp data"),
        AIMessage(content="Yes, it is on."),
        *state["messages"],
    ]
    state["turn_memories"] = {"key": "k", "text": "<memories>likes tea</memories>"}

    await _tool_loop_guard(state, _config(model))

    system, earlier, said, request = model.seen[0]
    assert isinstance(system, SystemMessage)
    assert "likes tea" in str(system.content)
    assert (earlier.content, said.content) == ("Is the lamp on?", "Yes, it is on.")
    assert isinstance(request, HumanMessage)
    text = str(request.content)
    assert text.startswith(QUESTION)
    assert "A storm" in text
    assert "An election" in text
    assert "search_web q" in text
    assert "old lamp data" not in text
    # The saved request is not the one with the results in it.
    assert state["messages"][4].content == QUESTION


async def test_an_image_in_the_request_is_kept() -> None:
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
    model = _model(AIMessage(content=ANSWER))
    state = _turn(
        _calls("search_web"),
        _result("search_web"),
        _calls("search_web", prefix="cut"),
        question=[{"type": "text", "text": QUESTION}, image],
    )

    await _tool_loop_guard(state, _config(model))

    content = model.seen[0][-1].content
    assert content[1] == image
    assert "A storm" in content[-1]["text"]


async def test_a_failed_lookup_is_listed_without_its_error() -> None:
    model = _model(AIMessage(content=ANSWER))
    state = _turn(
        _calls("search_web"),
        _result("search_web"),
        _calls("search_web"),
        _result("search_web", "Error: X. Call the tool again", status="error"),
        _calls("search_web", prefix="cut"),
    )

    await _tool_loop_guard(state, _config(model))

    text = str(model.seen[0][-1].content)
    assert "This lookup failed." in text
    assert "Call the tool again" not in text


@pytest.mark.parametrize(
    "reply",
    [
        AIMessage(content=""),
        AIMessage(content="<think>hm</think>"),
        _calls("search_web"),
        AIMessage(content='<tool_call>{"name": "search_web"}</tool_call>'),
        AIMessage(content='[TOOL_CALLS][{"name": "search_web"}]'),
        AIMessage(content="<function=search_web></function>"),
        AIMessage(content='<|tool_call|>{"name": "search_web"}'),
        AIMessage(content='{"name": "search_web", "arguments": {"query": "x"}}'),
        HomeAssistantError("down"),
        RuntimeError("down"),
    ],
)
async def test_no_usable_answer_gives_the_apology(reply: Any) -> None:
    model = _model(reply)

    result = await _tool_loop_guard(_searches(), _config(model))

    assert len(model.seen) == 1
    assert [type(m) for m in result["messages"]] == [ToolMessage, AIMessage]
    assert result["messages"][-1].content.startswith(APOLOGY)
    assert not result["messages"][-1].tool_calls


@pytest.mark.parametrize(
    "state",
    [
        # An action is cut off.
        _searches(cut_off="HassTurnOn"),
        # An action ran earlier in the turn.
        _turn(
            _calls("HassTurnOn"),
            _result("HassTurnOn", "{}"),
            _calls("search_web"),
            _result("search_web"),
            _calls("search_web", prefix="cut"),
        ),
        # No lookup succeeded.
        _turn(
            _calls("search_web"),
            _result("search_web", '{"error": "no key"}'),
            _calls("search_web", prefix="cut"),
        ),
        # A refused automation keeps its own text.
        _turn(
            _calls("add_automation"),
            _result("add_automation", f"{AUTOMATION_REFUSAL_PREFIX}: no such entity"),
            _calls("add_automation", prefix="cut"),
        ),
    ],
)
async def test_other_turns_get_no_model_call(state: Any) -> None:
    model = _model()

    result = await _tool_loop_guard(state, _config(model))

    assert model.seen == []
    assert result["messages"][-1].content.startswith(APOLOGY)


async def test_an_earlier_turns_action_does_not_matter() -> None:
    model = _model(AIMessage(content=ANSWER))
    state = _searches()
    state["messages"] = [
        HumanMessage(content="Lamp on"),
        _calls("HassTurnOn"),
        _result("HassTurnOn", "{}"),
        AIMessage(content="Done."),
        *state["messages"],
    ]

    result = await _tool_loop_guard(state, _config(model))

    assert result["messages"][-1].content == ANSWER


async def test_a_pin_line_still_comes_alone() -> None:
    pending: dict[str, Any] = {}
    reply = start_pin_turn(pending, "conv1", "unlock the garage door")
    register_pending_action(
        pending,
        {
            "tool_name": "HassTurnOff",
            "tool_args": {"name": "Garage Door Lock", "domain": ["lock"]},
            "user": "robot",
            "thread_id": "conv1",
            "turn_id": reply.turn_id,
        },
    )
    model = _model()

    result = await _tool_loop_guard(
        _searches(), _config(model, pending_actions=pending, pin_reply=reply)
    )

    assert model.seen == []
    assert [type(m) for m in result["messages"]] == [ToolMessage]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("search_web", True),
        ("brave_web_search", True),
        ("get_weather_forecast", True),
        ("homeassistant__GetLiveContext", True),
        ("llm__GetDateTime", True),
        ("todo__get_items", True),
        ("get_camera_history", True),
        ("get_and_analyze_camera_image", True),
        ("intent__HassGetState", True),
        ("intent__HassTurnOn", False),
        ("intent__HassMediaSearchAndPlay", False),
        ("HassStartTimer", False),
        # Named so before Home Assistant 2026.9, and by many MCP servers.
        ("calendar_get_events", True),
        ("web_search_exa", True),
        ("WebSearch", True),
        ("web_fetch", True),
        ("look_up_weather", True),
        ("find_my_phone", False),
        ("read_aloud", False),
        ("get_or_create_playlist", False),
        ("list_add_item", False),
        ("clear_search", False),
        ("search_then_play", False),
        ("search_and_play", False),
        ("SearchAndPlay", False),
        ("getaway_mode", False),
        ("media_player__play_media", False),
        ("script__get_ready", False),
        ("get_ready_for_bed", False),
        ("alarm_control", False),
        ("confirm_sensitive_action", False),
        ("upsert_memory", False),
        ("add_automation", False),
        ("", False),
    ],
)
def test_which_calls_are_lookups(name: str, expected: bool) -> None:  # noqa: FBT001
    config = _config(None)
    # A script exposed under its own name, as before Home Assistant 2026.9.
    config["configurable"]["hass"].states.get = lambda entity_id: (
        object() if entity_id == "script.get_ready_for_bed" else None
    )

    call = cast("Any", {"name": name, "args": {}, "id": "c"})
    assert _is_lookup_call(call, config) is expected


async def test_an_intent_script_is_not_a_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        graph_module, "intent_script_handlers", lambda _hass, _name: [object()]
    )
    call = cast("Any", {"name": "get_coffee", "args": {}, "id": "c"})
    assert _is_lookup_call(call, _config(None)) is False


@pytest.mark.parametrize("size", [6_000, 60_000])
async def test_large_results_are_shortened_to_fit(size: int) -> None:
    """The question survives, and what is sent stays inside the token budget."""
    model = _model(AIMessage(content=ANSWER))
    big = json.dumps({"results": ["A storm. " + 'é "x" ' * (size // 6)]})
    state = _turn(
        _calls("search_web"),
        _result("search_web", big),
        _calls("search_web"),
        _result("search_web", big),
        _calls("search_web", prefix="cut"),
    )
    budget = 3000
    config = _config(model)
    config["configurable"]["options"] = {
        "manage_context_with_tokens": "true",
        "max_tokens_in_context": budget,
        "chat_model_provider": "ollama",
    }

    result = await _tool_loop_guard(state, config)

    assert result["messages"][-1].content == ANSWER
    text = str(model.seen[0][-1].content)
    assert text.startswith(QUESTION)
    assert "A storm" in text
    trimmed = await graph_module._trim_messages_for_model(
        model.seen[0], config["configurable"]["options"], {}, _hass()
    )
    assert len(trimmed) == len(model.seen[0])


async def test_data_with_a_warning_is_not_a_failed_lookup() -> None:
    model = _model(AIMessage(content=ANSWER))
    state = _turn(
        _calls("search_web"),
        _result("search_web", '{"results": ["A storm"], "warning": "slow"}'),
        _calls("search_web", prefix="cut"),
    )

    result = await _tool_loop_guard(state, _config(model))

    assert result["messages"][-1].content == ANSWER
    assert "A storm" in str(model.seen[0][-1].content)


async def test_results_are_sent_as_json_once() -> None:
    model = _model(AIMessage(content=ANSWER))
    state = _turn(
        _calls("search_web"),
        _result("search_web", json.dumps({"title": 'Bouře "Eva"'})),
        _calls("search_web", prefix="cut"),
    )

    await _tool_loop_guard(state, _config(model))

    assert '{"title": "Bouře \\"Eva\\""}' in str(model.seen[0][-1].content)


async def test_calls_with_no_ids_keep_their_own_arguments() -> None:
    model = _model(AIMessage(content=ANSWER))
    calls = AIMessage(
        content="",
        tool_calls=[
            {"name": "get_entity_history", "args": {"id": key}, "id": ""}
            for key in ("A", "B")
        ],
    )
    state = _turn(
        calls,
        ToolMessage(content="data-A", name="get_entity_history", tool_call_id=""),
        ToolMessage(content="data-B", name="get_entity_history", tool_call_id=""),
        _calls("search_web", prefix="cut"),
    )

    await _tool_loop_guard(state, _config(model))

    text = str(model.seen[0][-1].content)
    assert '"arguments": {"id": "A"}, "result": "data-A"' in text
    assert '"arguments": {"id": "B"}, "result": "data-B"' in text


async def test_a_json_answer_is_not_taken_for_a_tool_call() -> None:
    answer = '{"name": "thermostat", "parameters": {"temperature": 21}}'

    result = await _tool_loop_guard(
        _searches(), _config(_model(AIMessage(content=answer)))
    )

    assert result["messages"][-1].content == answer


async def test_roles_alternate_in_the_final_call() -> None:
    """Some local chat templates refuse two messages of one role in a row."""
    model = _model(AIMessage(content=ANSWER))
    state = _searches()
    looked = _calls("GetLiveContext")
    looked.content = "Let me check."
    state["messages"] = [
        HumanMessage(content="Is the lamp on?"),
        looked,
        _result("GetLiveContext"),
        AIMessage(content="Yes."),
        HumanMessage(content="Unlock the door"),
        _calls("HassTurnOff"),
        _result("HassTurnOff"),
        *state["messages"],
    ]

    await _tool_loop_guard(state, _config(model))

    types_seen = [message.type for message in model.seen[0]]
    assert types_seen == ["system", "human", "ai", "human"]
    assert "Let me check." in model.seen[0][2].content
    assert "Yes." in model.seen[0][2].content


async def test_a_model_that_never_stops_searching_ends_in_one_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The real nodes, streamed: three searches run, a fourth does not.

    The stream carries no text for the final call. The conversation entity
    adds and speaks the graph's last message instead, once
    (test_recovered_reply_after_a_tool_call_is_added_and_spoken).
    """
    monkeypatch.setattr(graph_module, "_search_memories", AsyncMock(return_value=[]))
    ran: list[Any] = []

    async def _call_tool(tool_input: Any) -> Any:
        ran.append(tool_input.tool_name)
        return {"results": ["A storm"]}

    llm_api = types.SimpleNamespace(
        apis={}, routing_map={}, async_call_tool=_call_tool, api_prompt=""
    )
    model = _model(
        *(_calls("search_web", prefix=f"r{n}-") for n in range(4)),
        AIMessage(content=ANSWER),
    )
    graph = StateGraph(graph_module.State)
    graph.add_node("agent", graph_module._call_model)
    graph.add_node("action", graph_module._call_tools)
    graph.add_node("tool_loop_guard", _tool_loop_guard)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        graph_module._should_continue,
        {
            "action": "action",
            "tool_loop_guard": "tool_loop_guard",
            "summarize_and_remove_messages": END,
        },
    )
    graph.add_edge("action", "agent")
    graph.add_edge("tool_loop_guard", END)
    app = graph.compile(checkpointer=InMemorySaver(), store=InMemoryStore())
    config = _config(model, ha_llm_api=llm_api, langchain_tools={}, thread_id="t")
    tool = {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    async with asyncio.timeout(30):
        deltas = [
            delta
            async for delta in _stream_langgraph_to_ha(
                app.astream_events(
                    {
                        "messages": [HumanMessage(content=QUESTION)],
                        "selected_tools": [tool],
                        "tool_routing_map": {"search_web": "s"},
                    },
                    config=config,
                    version="v2",
                ),
                "conversation.hga",
            )
        ]

    assert ran == ["search_web"] * 3
    assert model.bound == [True] * 4 + [False]
    assert not [d for d in deltas if d.get("content")]
    results = [d for d in deltas if d.get("role") == "tool_result"]
    assert [cast("Any", d)["tool_call_id"] for d in results] == [
        f"r{n}-0" for n in range(4)
    ]
    assert "Not run" in json.dumps(results[-1], default=str)
    last = (await app.aget_state(config)).values["messages"][-1]
    assert isinstance(last, AIMessage)
    assert last.content == ANSWER
