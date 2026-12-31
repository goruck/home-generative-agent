# ruff: noqa: S101
"""The note about the tools on the user's request (#1279, #1283)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.exceptions import HomeAssistantError
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from custom_components.home_generative_agent.agent import graph as agent_graph

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

# Written out: this wording is what was replayed against the models.
PREFIX = "\n\n(Note for the assistant, not the user's words: "
NEWS = (
    "if the user asks for the news in any form, call search_web and answer from "
    "the results, in the user's language."
)
LIVE = (
    " how something in the home is now, such as a temperature, a light or a door, "
    "call homeassistant__GetLiveContext first, every time: you do not know it, and "
    "earlier answers are out of date."
)
NOTE = f"{PREFIX}{NEWS})"


def _tools(*names: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": name, "description": "", "parameters": {}},
        }
        for name in names
    ]


@pytest.mark.parametrize(
    ("name", "found"),
    [
        ("search_web", True),
        ("web_search", True),
        ("brave_web_search", True),
        ("mcp-brave__webSearch", True),
        ("internet-search", True),
        ("tavily_search", True),
        ("tavily-search", True),
        ("google_search", True),
        ("websearch", True),
        ("web-search__search", True),
        ("search", False),
        ("web-search__fetch_url", False),
        ("search_internet_radio", False),
        ("play_web_search", False),
        ("brave_local_search", False),
        ("search_wikipedia", False),
        ("search_youtube", False),
        ("get_web_page", False),
        ("webos__play_media", False),
        ("homeassistant__GetLiveContext", False),
    ],
)
def test_web_search_tool_is_found_by_name(name: str, *, found: bool) -> None:
    """A web search tool counts under its usual names, other searches do not."""
    tools = _tools("get_entity_history", name)
    assert agent_graph._web_search_tool_name(tools, {}) == (name if found else None)


def test_a_tool_without_a_name_is_skipped() -> None:
    """A malformed tool entry does not break the turn."""
    tools = [object(), {"function": None}, *_tools("search_web")]
    assert agent_graph._web_search_tool_name(tools, {}) == "search_web"


def test_this_house_search_comes_before_a_remote_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A remote house's search tool is named only when this one has none."""
    monkeypatch.setattr(
        agent_graph,
        "tool_origin",
        lambda _api, name: agent_graph.ToolOrigin(remote=name.startswith("cabin")),
    )
    remote, both = (
        _tools("cabin__search_web"),
        _tools("cabin__search_web", "search_web"),
    )
    assert agent_graph._web_search_tool_name(both, {}) == "search_web"
    assert agent_graph._web_search_tool_name(remote, {}) == "cabin__search_web"


async def test_a_dropped_search_tool_takes_its_note_with_it(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The retry without a refused search tool does not ask for that tool."""
    sent: list[Any] = []

    async def _invoke(*args: Any) -> Any:
        sent.append(args[3][-1].content)
        if len(sent) == 1:
            msg = "tools.0.custom.input_schema: input_schema is not supported"
            raise HomeAssistantError(msg)
        return AIMessage(content="ok")

    monkeypatch.setattr(agent_graph, "_invoke_chat_model_with_sampling_rebind", _invoke)
    monkeypatch.setattr(agent_graph, "_bind_model_tools", lambda model, _tools: model)

    await agent_graph._invoke_chat_model_with_schema_recovery(
        hass,
        MagicMock(),
        MagicMock(),
        [HumanMessage(content="Read me the news")],
        {},
        _tools("search_web", "get_entity_history"),
    )

    assert sent == ["Read me the news" + NOTE, "Read me the news"]


@pytest.mark.parametrize(
    ("names", "note"),
    [
        (("search_web",), f"{PREFIX}{NEWS})"),
        (("homeassistant__GetLiveContext",), f"{PREFIX}if the user asks{LIVE})"),
        (
            ("homeassistant__GetLiveContext", "search_web"),
            f"{PREFIX}{NEWS} If they ask{LIVE})",
        ),
        (("get_entity_history",), ""),
        ((), ""),
    ],
)
def test_note_names_only_the_tools_of_the_turn(
    names: tuple[str, ...], note: str
) -> None:
    """Each part of the note depends on its own tool."""
    assert agent_graph._request_note(_tools(*names), {}) == note


def test_live_state_part_is_for_this_house_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A remote house's live state tool does not answer for this home."""
    monkeypatch.setattr(
        agent_graph,
        "tool_origin",
        lambda _api, name: agent_graph.ToolOrigin(remote=name.startswith("cabin")),
    )
    remote = _tools("cabin__GetLiveContext")
    assert agent_graph._request_note(remote, {}) == ""
    both = [*remote, *_tools("homeassistant__GetLiveContext")]
    assert "call homeassistant__GetLiveContext first" in agent_graph._request_note(
        both, {}
    )


def test_note_goes_on_the_last_request_only() -> None:
    """Earlier requests, and the results after this one, stay as they are."""
    messages: list[Any] = [
        SystemMessage(content="SYS"),
        HumanMessage(content="Hello"),
        AIMessage(content="Hi"),
        HumanMessage(content="Read me the news", id="h2"),
        AIMessage(
            content="", tool_calls=[{"name": "search_web", "args": {}, "id": "c1"}]
        ),
        ToolMessage(content="{}", tool_call_id="c1"),
    ]
    before = [m.model_copy(deep=True) for m in messages]

    noted = agent_graph._with_request_note(messages, _tools("search_web"), {})

    assert noted[3].content == "Read me the news" + NOTE
    assert noted[3].id == "h2"
    assert noted[:3] + noted[4:] == messages[:3] + messages[4:]
    assert messages == before


def test_note_follows_an_attachment() -> None:
    """A request with an image keeps its parts and gets the note as text."""
    parts: list[Any] = [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
    ]
    noted = agent_graph._with_request_note(
        [HumanMessage(content=parts)], _tools("search_web"), {}
    )
    assert noted[0].content == [*parts, {"type": "text", "text": NOTE.strip()}]
    assert len(parts) == 2


@pytest.mark.parametrize("tools", [[], _tools("get_entity_history")])
def test_no_note_leaves_the_input_alone(tools: list[dict[str, Any]]) -> None:
    """A turn with neither tool is sent as before."""
    messages: list[Any] = [HumanMessage(content="Read me the news")]
    assert agent_graph._with_request_note(messages, tools, {}) is messages


async def test_call_model_sends_the_note_and_keeps_the_saved_request(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model sees the note; the saved request is neither changed nor removed."""
    sent: list[Any] = []

    async def _invoke(_model: Any, messages: list[Any], *_a: Any, **_k: Any) -> Any:
        sent.extend(messages)
        return AIMessage(content="ok")

    async def _trim(messages: list[Any], *_a: Any, **_k: Any) -> list[Any]:
        return messages

    monkeypatch.setattr(agent_graph, "_invoke_model", _invoke)
    monkeypatch.setattr(agent_graph, "_trim_messages_for_model", _trim)
    monkeypatch.setattr(agent_graph, "_bind_model_tools", lambda model, _tools: model)
    store = MagicMock()
    store.asearch = AsyncMock(return_value=[])
    request = HumanMessage(content="Read me the news", id="h1")
    state: Any = {
        "messages": [request],
        "selected_tools": _tools("search_web"),
        "summary": "",
        "tool_routing_map": {},
    }
    config: Any = {
        "configurable": {
            "chat_model": MagicMock(),
            "user_id": "u",
            "hass": hass,
            "options": {},
            "prompt": "STABLE",
            "ha_llm_api": None,
        }
    }

    result = await agent_graph._call_model(state, config, store=store)

    assert sent[-1].content == "Read me the news" + NOTE
    assert request.content == "Read me the news"
    assert result["messages_to_remove"] == []
    # The memory lookup is for what the user said.
    assert "call search_web" not in store.asearch.await_args.kwargs["query"]
