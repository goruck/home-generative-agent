# ruff: noqa: S101
"""HA 2026.10 wraps tool call results in ``llm.ToolResult`` (issue #735)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from langchain_core.messages import ToolMessage

from custom_components.home_generative_agent.agent import graph, helpers
from custom_components.home_generative_agent.agent.helpers import (
    PinReply,
    tool_call_data,
)
from custom_components.home_generative_agent.agent.tools import confirm_sensitive_action
from custom_components.home_generative_agent.const import (
    CONF_CRITICAL_ACTION_PIN_HASH,
    CONF_CRITICAL_ACTION_PIN_SALT,
)
from custom_components.home_generative_agent.core.utils import hash_pin


@dataclass(slots=True)
class _ToolResult:
    """Same shape as HA 2026.10's ``llm.ToolResult``."""

    data: Any
    error: bool = False


@pytest.fixture
def tool_result_cls(monkeypatch: pytest.MonkeyPatch) -> type:
    """Return ``llm.ToolResult``, installing a stand-in on HA < 2026.10."""
    existing = getattr(llm, "ToolResult", None)
    if existing is not None:
        return existing
    monkeypatch.setattr(llm, "ToolResult", _ToolResult, raising=False)
    return _ToolResult


class _FakeAPI:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[str] = []

    async def async_call_tool(self, tool_input: Any) -> Any:
        self.calls.append(tool_input.tool_name)
        return self.result


def test_tool_call_data_unwraps_a_tool_result(tool_result_cls: type) -> None:
    data = {"success": True, "result": "Lights: on"}

    unwrapped = tool_call_data(tool_result_cls(data=data))

    assert unwrapped.data == data
    assert unwrapped.error is False


def test_tool_call_data_keeps_the_error_flag(tool_result_cls: type) -> None:
    unwrapped = tool_call_data(tool_result_cls(data={"error": "x"}, error=True))

    assert unwrapped.error is True


def test_tool_call_data_passes_a_pre_2026_10_dict_through() -> None:
    data = {"success": True}

    assert tool_call_data(data) == (data, False)


def _ctx(api: _FakeAPI) -> graph.ToolExecutionContext:
    return graph.ToolExecutionContext(
        hass=MagicMock(),
        store=MagicMock(),
        config=cast("Any", {"configurable": {}}),
        ha_llm_api=api,
        critical_actions=[],
        pin_enabled=False,
        pin_hash=None,
        pin_salt=None,
        pending_actions={},
        state=cast("Any", {}),
    )


async def test_ha_tool_result_reaches_the_model_as_its_data(
    tool_result_cls: type,
) -> None:
    """
    Field case: every HA tool call failed on 2026.10.

    "Tool homeassistant__GetLiveContext raised during gather: TypeError('Object
    of type ToolResult is not JSON serializable')".
    """
    data = {"success": True, "result": "Kitchen light: on"}
    api = _FakeAPI(tool_result_cls(data=data))

    message = await graph._run_ha_tool("GetLiveContext", {}, _ctx(api), {"id": "call1"})

    assert api.calls == ["GetLiveContext"]
    assert json.loads(cast("str", message.content)) == data
    assert message.status == "success"


async def test_an_mcp_tool_reporting_its_own_failure_is_an_error_message(
    tool_result_cls: type,
) -> None:
    """The MCP error flag is unset; the failure is in the text (#1067)."""
    text = json.dumps({"success": False, "error": "No exposed entities"})
    data = {"content": [{"type": "text", "text": text}], "isError": False}
    api = _FakeAPI(tool_result_cls(data=data))

    message = await graph._run_ha_tool("GetLiveContext", {}, _ctx(api), {"id": "call1"})

    assert message.status == "error"
    # The model still reads the tool's own words.
    assert json.loads(cast("str", message.content)) == data
    # So a model that then says nothing does not get "Done.".
    assert not graph._result_succeeded(message)


async def test_ha_tool_error_result_is_an_error_message(
    tool_result_cls: type,
) -> None:
    api = _FakeAPI(tool_result_cls(data={"error": "Boom"}, error=True))

    message = await graph._run_ha_tool("GetLiveContext", {}, _ctx(api), {"id": "call1"})

    assert message.status == "error"


def _pin_config(api: _FakeAPI) -> dict[str, Any]:
    hashed, salt = hash_pin("1234")
    return {
        "configurable": {
            "options": {
                CONF_CRITICAL_ACTION_PIN_HASH: hashed,
                CONF_CRITICAL_ACTION_PIN_SALT: salt,
            },
            "pending_actions": {
                "aid": {
                    "tool_name": "HassTurnOff",
                    "tool_args": {"domain": ["lock"], "name": "Front Door"},
                    "user": "u1",
                    "thread_id": "conv1",
                    "reply_turn": "turn2",
                }
            },
            "user_id": "u1",
            "thread_id": "conv1",
            "pin_reply": PinReply("1234", turn_id="turn2"),
            "ha_llm_api": api,
            "hass": None,
        }
    }


async def test_pin_confirmed_action_reports_completion(
    tool_result_cls: type,
) -> None:
    """
    The confirmed action ran; its reply must not crash on serialization.

    Before the fix the unlock happened and the user got an error instead.
    """
    api = _FakeAPI(tool_result_cls(data={"success": True, "result": "Unlocked"}))
    confirm = cast("Any", confirm_sensitive_action).coroutine

    reply = json.loads(
        await confirm("aid", "1234", config=_pin_config(api), store=None)
    )

    assert api.calls == ["HassTurnOff"]
    assert reply["status"] == "completed"
    assert reply["result"] == {"success": True, "result": "Unlocked"}


async def test_pin_confirmed_action_error_result_is_a_failure(
    tool_result_cls: type,
) -> None:
    """
    A tool that reports failure through the error flag did not lock or unlock.

    It gets the same reply as a raised error, and the confirmation is used up.
    """
    api = _FakeAPI(tool_result_cls(data={"error": "Lock jammed"}, error=True))
    config = _pin_config(api)
    confirm = cast("Any", confirm_sensitive_action).coroutine

    reply = await confirm("aid", "1234", config=config, store=None)

    assert api.calls == ["HassTurnOff"]
    assert "completed" not in reply
    assert "Lock jammed" in reply
    assert "can ask again" in reply
    assert "aid" not in config["configurable"]["pending_actions"]
    # Not re-run by a second confirm: the confirmation was used up.
    again = await confirm("aid", "1234", config=config, store=None)
    assert "not found or expired" in again
    assert api.calls == ["HassTurnOff"]


async def test_raised_error_uses_up_the_confirmation() -> None:
    """A tool that raises gets the same treatment as one that flags an error."""

    class _RaisingAPI(_FakeAPI):
        async def async_call_tool(self, tool_input: Any) -> Any:
            self.calls.append(tool_input.tool_name)
            msg = "Lock timed out"
            raise HomeAssistantError(msg)

    api = _RaisingAPI(None)
    config = _pin_config(api)
    confirm = cast("Any", confirm_sensitive_action).coroutine

    first = await confirm("aid", "1234", config=config, store=None)
    second = await confirm("aid", "1234", config=config, store=None)

    assert "Lock timed out" in first
    assert "not found or expired" in second
    assert api.calls == ["HassTurnOff"]


async def test_concurrent_confirmations_run_the_action_once(
    tool_result_cls: type,
) -> None:
    """Two confirmations in one asyncio.gather batch actuate the device once."""

    class _YieldingAPI(_FakeAPI):
        async def async_call_tool(self, tool_input: Any) -> Any:
            # Yield so the second confirmation runs while the first is in flight.
            await asyncio.sleep(0)
            return await super().async_call_tool(tool_input)

    api = _YieldingAPI(tool_result_cls(data={"success": True, "result": "Unlocked"}))
    config = _pin_config(api)
    confirm = cast("Any", confirm_sensitive_action).coroutine

    replies = await asyncio.gather(
        confirm("aid", "1234", config=config, store=None),
        confirm("aid", "1234", config=config, store=None),
    )

    assert api.calls == ["HassTurnOff"]
    assert sum('"completed"' in reply for reply in replies) == 1


def test_failed_live_context_is_not_rewritten_as_all_clear() -> None:
    """A failed lookup must never read as "No open windows were found"."""
    content = json.dumps({"result": "Context unavailable"})
    tool_call: dict[str, Any] = {"id": "call1", "name": "GetLiveContext"}
    message = ToolMessage(
        content=content, tool_call_id="call1", name="GetLiveContext", status="error"
    )

    filtered = graph._maybe_filter_open_state_tool_response(
        message, tool_call, tool_call, "GetLiveContext", "are any windows open?"
    )

    assert filtered.content == content


async def test_a_half_done_call_reaches_the_model_as_success_naming_the_rest(
    tool_result_cls: type,
) -> None:
    """It acted, so no error; its content says which targets failed (#948)."""
    data = {
        "response_type": "action_done",
        "data": {
            "success": [{"type": "entity", "name": "Front Lock", "id": "lock.f"}],
            "failed": [{"type": "entity", "name": "Back Lock", "id": "lock.b"}],
        },
    }
    api = _FakeAPI(tool_result_cls(data=data))

    message = await graph._run_ha_tool("GetLiveContext", {}, _ctx(api), {"id": "call1"})

    assert message.status == "success"
    content = json.loads(cast("str", message.content))
    assert content["failed_devices"] == ["Back Lock"]


# --- #1097: a script that reports its own failure ---------------------------- #

_SCRIPT_FAILED = {"result": {"success": False, "error": "Lock jammed"}}


async def test_a_pin_confirmed_script_that_reports_failure_may_have_run(
    tool_result_cls: type,
) -> None:
    """
    Home Assistant's script tool sets no error flag: the failure is the script's.

    It may have acted before it failed, so the reply says "may have run" and
    does not invite a second unlock (#1097).
    """
    api = _FakeAPI(tool_result_cls(data=_SCRIPT_FAILED))
    config = _pin_config(api)
    confirm = cast("Any", confirm_sensitive_action).coroutine

    reply = await confirm("aid", "1234", config=config, store=None)

    assert api.calls == ["HassTurnOff"]
    assert "completed" not in reply
    # The script's own words, quoted alone, not its whole answer.
    assert 'reported a problem: "Lock jammed".' in reply
    assert "Do not repeat the action" in reply
    assert "can ask again" not in reply
    pin_reply = config["configurable"]["pin_reply"]
    assert pin_reply.outcome == "unknown"
    # The confirmation is used up.
    again = await confirm("aid", "1234", config=config, store=None)
    assert "not found or expired" in again
    assert api.calls == ["HassTurnOff"]


@pytest.mark.parametrize(
    "data",
    [
        # A soft note after acting is the script's own business.
        {"result": {"success": True, "error": "Notification not sent"}},
        {"result": {"error": "Notification not sent"}},
        # Not the script tool's shape.
        {"result": {"success": False}, "extra": 1},
        {"result": "done"},
        {"result": [{"success": False}]},
    ],
)
async def test_other_script_answers_still_read_as_done(
    tool_result_cls: type, data: dict[str, Any]
) -> None:
    api = _FakeAPI(tool_result_cls(data=data))
    confirm = cast("Any", confirm_sensitive_action).coroutine

    reply = json.loads(
        await confirm("aid", "1234", config=_pin_config(api), store=None)
    )

    assert reply["status"] == "completed"


@pytest.mark.parametrize(
    ("result", "said"),
    [
        ({"success": False, "error": "Lock jammed"}, "Lock jammed"),
        ({"success": False, "message": "Door ajar"}, "Door ajar"),
        ({"success": False, "error": "  "}, "success: false"),
        ({"success": False}, "success: false"),
    ],
)
def test_script_reported_failure_reads_the_scripts_words(
    result: dict[str, Any], said: str
) -> None:
    payload = {"result": result}
    assert helpers.script_reported_failure(payload) == said
    # As the tool message carries it, and encoded once more.
    assert helpers.script_reported_failure(json.dumps(payload)) == said
    assert helpers.script_reported_failure(json.dumps(json.dumps(payload))) == said


async def test_a_script_that_reports_failure_is_not_done_nor_try_again(
    tool_result_cls: type,
) -> None:
    """On a normal turn, a silent model must not get "Done." for it (#1097)."""
    api = _FakeAPI(tool_result_cls(data=_SCRIPT_FAILED))

    message = await graph._run_ha_tool("unlock_door", {}, _ctx(api), {"id": "call1"})

    # The model still reads the script's own words.
    assert json.loads(cast("str", message.content)) == _SCRIPT_FAILED
    assert not graph._result_succeeded(message)
    # It may have acted: the line that does not ask to try again.
    assert graph._result_partly_acted(message)
