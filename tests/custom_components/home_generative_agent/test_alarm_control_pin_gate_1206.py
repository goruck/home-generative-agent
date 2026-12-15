# ruff: noqa: S101
"""
#1206: the `alarm_control` tool goes through the Critical Action PIN check.

The tool is this integration's own, and the check ran only on Home
Assistant's tools, so a panel anyone can disarm without its code (#1055) was
disarmed with no PIN, and a template panel's actions (#780) were never
screened. These tests run the real tool through the graph's tool node.
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.setup import async_setup_component
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.store.memory import InMemoryStore

import custom_components.home_generative_agent.agent.graph as agent_graph
from custom_components.home_generative_agent.agent import tools as hga_tools
from custom_components.home_generative_agent.agent.helpers import (
    PIN_OUTCOME_DONE,
    PIN_OUTCOME_FAILED,
    PIN_OUTCOME_UNKNOWN,
    PinReply,
)
from custom_components.home_generative_agent.const import (
    CONF_CRITICAL_ACTION_PIN_HASH,
    CONF_CRITICAL_ACTION_PIN_SALT,
    CONF_CRITICAL_ACTIONS,
)
from custom_components.home_generative_agent.core.utils import hash_pin

if TYPE_CHECKING:
    from collections.abc import Iterator

    from homeassistant.core import HomeAssistant, ServiceCall

OPEN = "alarm_control_panel.open_panel"
CODED = "alarm_control_panel.coded"
ALARM_CODE = "4321"
PIN = "1234"
_TOOLS = {
    "alarm_control": hga_tools.alarm_control,
    "confirm_sensitive_action": hga_tools.confirm_sensitive_action,
}
_SERVICES = ("alarm_disarm", "alarm_arm_home", "alarm_arm_away")
_STATE_AFTER = {
    "alarm_disarm": "disarmed",
    "alarm_arm_home": "armed_home",
    "alarm_arm_away": "armed_away",
}


@pytest.fixture(autouse=True)
def _no_settle_wait() -> Iterator[None]:
    """Skip the tool's wait for the panel's state."""
    real_sleep = asyncio.sleep

    async def _sleep(_delay: float) -> None:
        await real_sleep(0)

    with patch.object(hga_tools.asyncio, "sleep", _sleep):
        yield


class _Home:
    """A house with two panels, its alarm services recorded, and one chat."""

    def __init__(self, hass: HomeAssistant, *, pin: bool = True) -> None:
        self.hass = hass
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail: Exception | None = None
        self.moves = True
        self.pending: dict[str, dict[str, Any]] = {}
        self.options: dict[str, Any] = {}
        if pin:
            hashed, salt = hash_pin(PIN)
            self.options = {
                CONF_CRITICAL_ACTION_PIN_HASH: hashed,
                CONF_CRITICAL_ACTION_PIN_SALT: salt,
            }
        for service in _SERVICES:
            hass.services.async_register("alarm_control_panel", service, self._handle)

    async def _handle(self, call: ServiceCall) -> None:
        self.calls.append((call.service, dict(call.data)))
        if self.fail is not None:
            raise self.fail
        if self.moves:
            entity_id = call.data["entity_id"]
            old = self.hass.states.get(entity_id)
            self.hass.states.async_set(
                entity_id,
                _STATE_AFTER[call.service],
                old.attributes if old is not None else {},
            )

    async def turn(
        self, tool: str, args: dict[str, Any], *, text: str, turn_id: str
    ) -> tuple[ToolMessage, PinReply]:
        """Run one tool call through the tool node, as one user turn."""
        pin_reply = PinReply(text, turn_id=turn_id)
        config: Any = {
            "configurable": {
                "langchain_tools": _TOOLS,
                "ha_llm_api": None,
                "options": self.options,
                "hass": self.hass,
                "pending_actions": self.pending,
                "user_id": "u1",
                "thread_id": "conv1",
                "pin_reply": pin_reply,
            }
        }
        state: Any = {
            "messages": [
                HumanMessage(content=text),
                AIMessage(
                    content="", tool_calls=[{"name": tool, "args": args, "id": "c1"}]
                ),
            ],
            "tool_routing_map": {},
        }
        # A tool's injected config is the run's, as inside a graph node.
        token = var_child_runnable_config.set(config)
        try:
            result = await agent_graph._call_tools(state, config, store=InMemoryStore())
        finally:
            var_child_runnable_config.reset(token)
        (message,) = result["messages"]
        return message, pin_reply

    async def ask(self, **args: Any) -> ToolMessage:
        """Ask the alarm tool for something, in the request's own turn."""
        message, _ = await self.turn(
            "alarm_control", args, text="disarm the alarm", turn_id="turn1"
        )
        return message

    async def answer_pin(self, pin: str = PIN) -> tuple[ToolMessage, PinReply]:
        """Give the PIN in the next message, as the reply to the prompt."""
        ((action_id, action),) = self.pending.items()
        # What the conversation agent records once the prompt was delivered.
        action.update(reply_turn="turn2", disclosed=True)
        return await self.turn(
            "confirm_sensitive_action",
            {"action_id": action_id, "pin": pin},
            text=pin,
            turn_id="turn2",
        )


@pytest.fixture
async def home(hass: HomeAssistant) -> _Home:
    """Set up a panel that takes no code and one that asks for its own."""
    hass.states.async_set(
        OPEN, "armed_away", {"code_format": None, "friendly_name": "Shed Alarm"}
    )
    hass.states.async_set(
        CODED, "armed_away", {"code_format": "number", "friendly_name": "House Alarm"}
    )
    return _Home(hass)


def _requires_pin(message: ToolMessage) -> dict[str, Any] | None:
    try:
        payload = json.loads(str(message.content))
    except json.JSONDecodeError:
        return None
    if isinstance(payload, dict) and payload.get("status") == "requires_pin":
        return payload
    return None


async def test_disarming_a_panel_without_a_code_asks_for_the_pin(home: _Home) -> None:
    """Nothing runs, and the prompt names the panel but never the alarm code."""
    message = await home.ask(entity_id=OPEN, state="disarm", code=ALARM_CODE)

    payload = _requires_pin(message)
    assert payload is not None
    assert home.calls == []
    assert "Shed Alarm" in payload["action"]
    assert "disarm" in payload["action"]
    assert ALARM_CODE not in str(message.content)
    (action,) = home.pending.values()
    assert action["tool_name"] == "alarm_control"
    assert action["tool_args"]["entity_id"] == OPEN


async def test_the_pin_runs_the_held_disarm_once(home: _Home) -> None:
    """The PIN's reply disarms the panel the prompt named, with the code given."""
    await home.ask(entity_id=OPEN, state="disarm", code=ALARM_CODE)

    message, pin_reply = await home.answer_pin()

    assert json.loads(str(message.content))["status"] == "completed"
    assert home.calls == [("alarm_disarm", {"entity_id": OPEN, "code": ALARM_CODE})]
    assert home.pending == {}
    assert pin_reply.outcome == PIN_OUTCOME_DONE
    assert "Shed Alarm" in (pin_reply.confirmed or "")
    assert ALARM_CODE not in (pin_reply.confirmed or "")


async def test_a_wrong_pin_runs_nothing(home: _Home) -> None:
    await home.ask(entity_id=OPEN, state="disarm", code=ALARM_CODE)

    message, _ = await home.answer_pin("9999")

    assert message.status == "error"
    assert home.calls == []


async def test_a_panel_found_by_name_is_held_as_the_panel_it_resolves_to(
    home: _Home,
) -> None:
    """The check reads the panel the tool would act on, not the model's words."""
    message = await home.ask(name="open panel", state="disarm", code=ALARM_CODE)

    assert _requires_pin(message) is not None
    (action,) = home.pending.values()
    assert action["tool_args"]["entity_id"] == OPEN


async def test_a_panel_that_asks_for_its_own_code_is_not_held(home: _Home) -> None:
    message = await home.ask(entity_id=CODED, state="disarm", code=ALARM_CODE)

    assert _requires_pin(message) is None
    assert home.calls == [("alarm_disarm", {"entity_id": CODED, "code": ALARM_CODE})]
    assert home.pending == {}


async def test_arming_a_panel_without_a_code_is_not_held(home: _Home) -> None:
    """The default rule holds disarming only."""
    home.hass.states.async_set(OPEN, "disarmed", {"code_format": None})

    message = await home.ask(entity_id=OPEN, state="arm_away", code=ALARM_CODE)

    assert _requires_pin(message) is None
    assert [service for service, _ in home.calls] == ["alarm_arm_away"]


async def test_a_rule_naming_the_panel_s_service_holds_the_tool(
    hass: HomeAssistant,
) -> None:
    """A user's own alarm rule covers the tool as it covers a service call."""
    hass.states.async_set(CODED, "armed_away", {"code_format": "number"})
    home = _Home(hass)
    home.options[CONF_CRITICAL_ACTIONS] = [
        {"domain": "alarm_control_panel", "service": "alarm_disarm"}
    ]

    message = await home.ask(entity_id=CODED, state="disarm", code=ALARM_CODE)

    assert _requires_pin(message) is not None
    assert home.calls == []


async def test_without_a_pin_set_up_the_tool_runs_as_before(
    hass: HomeAssistant,
) -> None:
    hass.states.async_set(OPEN, "armed_away", {"code_format": None})
    home = _Home(hass, pin=False)

    message = await home.ask(entity_id=OPEN, state="disarm", code=ALARM_CODE)

    assert _requires_pin(message) is None
    assert len(home.calls) == 1


async def test_a_template_panel_s_critical_action_holds_the_tool(
    hass: HomeAssistant,
) -> None:
    """#780's check now runs in a conversation, not only in its own test."""
    hass.states.async_set("lock.front_door", "locked")
    assert await async_setup_component(
        hass,
        "template",
        {
            "template": [
                {
                    "alarm_control_panel": [
                        {
                            "name": "House",
                            "code_arm_required": False,
                            "code_format": "no_code",
                            "disarm": [
                                {
                                    "action": "lock.unlock",
                                    "target": {"entity_id": "lock.front_door"},
                                }
                            ],
                            "arm_away": [],
                        }
                    ]
                }
            ]
        },
    )
    await hass.async_block_till_done()
    hashed, salt = hash_pin(PIN)
    pending: dict[str, dict[str, Any]] = {}
    config: Any = {
        "configurable": {
            "langchain_tools": _TOOLS,
            "ha_llm_api": None,
            "options": {
                CONF_CRITICAL_ACTION_PIN_HASH: hashed,
                CONF_CRITICAL_ACTION_PIN_SALT: salt,
            },
            "hass": hass,
            "pending_actions": pending,
            "user_id": "u1",
            "thread_id": "conv1",
            "pin_reply": PinReply("disarm", turn_id="turn1"),
        }
    }
    args = {"entity_id": "alarm_control_panel.house", "state": "disarm", "code": "1"}
    state: Any = {
        "messages": [
            HumanMessage(content="disarm"),
            AIMessage(
                content="",
                tool_calls=[{"name": "alarm_control", "args": args, "id": "c1"}],
            ),
        ],
        "tool_routing_map": {},
    }

    result = await agent_graph._call_tools(state, config, store=InMemoryStore())

    assert _requires_pin(result["messages"][0]) is not None
    lock = hass.states.get("lock.front_door")
    assert lock is not None
    assert lock.state == "locked"
    assert len(pending) == 1


async def test_the_panel_refusing_the_code_is_a_failure(home: _Home) -> None:
    """A wrong alarm code after the right PIN did not disarm anything."""
    await home.ask(entity_id=OPEN, state="disarm", code=ALARM_CODE)
    home.fail = ServiceValidationError("Invalid alarm code")

    message, pin_reply = await home.answer_pin()

    assert message.status == "error"
    assert "Invalid alarm code" in str(message.content)
    assert pin_reply.outcome == PIN_OUTCOME_FAILED
    assert home.pending == {}


async def test_a_panel_that_did_not_change_is_not_called_a_failure(
    home: _Home,
) -> None:
    """The service ran; "failed" would invite a second disarm."""
    await home.ask(entity_id=OPEN, state="disarm", code=ALARM_CODE)
    home.moves = False

    message, pin_reply = await home.answer_pin()

    assert pin_reply.outcome == PIN_OUTCOME_UNKNOWN
    assert message.status != "error"
    assert "may have run" in str(message.content)
    assert len(home.calls) == 1


async def test_an_unexpected_error_after_the_pin_may_have_run(home: _Home) -> None:
    await home.ask(entity_id=OPEN, state="disarm", code=ALARM_CODE)
    home.fail = RuntimeError("token=abc")

    message, pin_reply = await home.answer_pin()

    assert pin_reply.outcome == PIN_OUTCOME_UNKNOWN
    assert "token=abc" not in str(message.content)


async def test_a_held_panel_that_is_gone_is_not_swapped_for_another(
    home: _Home,
) -> None:
    """The PIN approved one panel: with it removed, the other is not disarmed."""
    await home.ask(entity_id=OPEN, state="disarm", code=ALARM_CODE)
    home.hass.states.async_remove(OPEN)

    message, _ = await home.answer_pin()

    assert message.status == "error"
    assert home.calls == []
    assert home.pending == {}


async def test_a_request_the_tool_refuses_asks_for_no_pin(home: _Home) -> None:
    """No code: the tool says so, and no PIN prompt is made for a call that fails."""
    message = await home.ask(entity_id=OPEN, state="disarm")

    assert message.status == "error"
    assert "Alarm code required" in str(message.content)
    assert home.pending == {}
    assert home.calls == []


@pytest.mark.parametrize("state", ["stay", "arm", "unlock", "armed"])
async def test_an_unknown_state_is_refused_not_read_as_disarm(
    home: _Home, state: str
) -> None:
    """Any word the tool did not know used to disarm the panel."""
    message = await home.ask(entity_id=CODED, state=state, code=ALARM_CODE)

    assert message.status == "error"
    assert "Unknown alarm state" in str(message.content)
    assert home.calls == []


async def test_no_state_arms_home_as_the_tool_says(home: _Home) -> None:
    home.hass.states.async_set(CODED, "disarmed", {"code_format": "number"})

    await home.ask(entity_id=CODED, code=ALARM_CODE)

    assert [service for service, _ in home.calls] == ["alarm_arm_home"]


def test_the_state_map_reads_each_spelling() -> None:
    assert hga_tools._map_alarm_service("") == "alarm_arm_home"
    assert hga_tools._map_alarm_service("disarmed") == "alarm_disarm"
    assert hga_tools._map_alarm_service("armed_night") == "alarm_arm_night"
    with pytest.raises(HomeAssistantError):
        hga_tools._map_alarm_service("open")


async def test_a_null_code_is_no_code(home: _Home) -> None:
    """The check reads the arguments as the tool gets them: null is left out."""
    message = await home.ask(entity_id=OPEN, state="disarm", code=None)

    assert message.status == "error"
    assert "Alarm code required" in str(message.content)
    assert home.pending == {}
    assert home.calls == []


async def test_a_slot_the_tool_does_not_take_gives_no_code(home: _Home) -> None:
    message = await home.ask(entity_id=OPEN, state="disarm", floor="4321")

    assert _requires_pin(message) is None
    assert home.pending == {}
    assert home.calls == []


async def test_the_tool_runs_the_call_that_was_screened(home: _Home) -> None:
    """A panel removed after the check is not swapped for the one left."""
    run = agent_graph._run_langchain_tool

    async def _remove_then_run(*args: Any) -> ToolMessage:
        home.hass.states.async_remove(CODED)
        return await run(*args)

    with patch.object(agent_graph, "_run_langchain_tool", _remove_then_run):
        await home.ask(entity_id=CODED, state="disarm", code=ALARM_CODE)

    assert [data["entity_id"] for _, data in home.calls] == [CODED]
    assert home.pending == {}


async def test_the_held_tool_is_this_integration_s_own(home: _Home) -> None:
    """The PIN reply's turn offers the tool again from its own API."""
    await home.ask(entity_id=OPEN, state="disarm", code=ALARM_CODE)

    (action,) = home.pending.values()
    assert action["api_id"] == "hga_local"
    assert action["remote"] is False
