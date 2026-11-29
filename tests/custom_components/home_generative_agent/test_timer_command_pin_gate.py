# ruff: noqa: S101
"""
A command left for Home Assistant to run later needs the PIN now.

A timer given a command, or Home Assistant 2026.12's scheduled command, runs
that command when the delay ends as a new conversation on the agent the
request named. This integration names none, so the command runs on Home
Assistant's own agent, past this gate: "in a minute, unlock the front door"
unlocked it with no PIN.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from homeassistant.components.homeassistant.exposed_entities import (
    async_expose_entity,
)
from homeassistant.setup import async_setup_component

from custom_components.home_generative_agent.agent.graph import (
    _is_critical_action,
    _prepare_tool_args,
)
from custom_components.home_generative_agent.agent.helpers import runs_a_command_later
from custom_components.home_generative_agent.agent.pin_messages import (
    describe_pending_action,
)
from custom_components.home_generative_agent.agent.rule_entities import (
    expand_critical_rules,
)
from custom_components.home_generative_agent.const import (
    RECOMMENDED_CRITICAL_ACTIONS,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant


@pytest.fixture
async def home(hass: HomeAssistant) -> HomeAssistant:
    """Set up an exposed lock, which a direct unlock needs the PIN for."""
    assert await async_setup_component(hass, "homeassistant", {})
    hass.states.async_set("lock.front_door", "locked", {"friendly_name": "Front Door"})
    async_expose_entity(hass, "conversation", "lock.front_door", should_expose=True)
    return hass


def _held(hass: HomeAssistant, tool_name: str, args: dict[str, Any]) -> bool:
    return _is_critical_action(
        dict(args),
        expand_critical_rules(hass, RECOMMENDED_CRITICAL_ACTIONS),
        tool_name,
        hass,
    )


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        (
            "intent__HassStartTimer",
            {"minutes": 1, "conversation_command": "unlock the front door"},
        ),
        # The name an older Home Assistant gave the tool.
        (
            "HassStartTimer",
            {"seconds": 5, "conversation_command": "unlock the front door"},
        ),
        # A command that names nothing critical is held too: its words
        # cannot be read for what it will do.
        (
            "intent__HassStartTimer",
            {"minutes": 1, "conversation_command": "turn on the kitchen light"},
        ),
        ("intent__schedule_command", {"command": "Unlock the front door"}),
        ("intent__schedule_command", {"minutes": 1}),
    ],
)
async def test_a_command_run_later_needs_the_pin(
    home: HomeAssistant, tool_name: str, args: dict[str, Any]
) -> None:
    """The command runs where this gate cannot see it, so it is held now."""
    assert _held(home, tool_name, args)


@pytest.mark.parametrize(
    "args",
    [
        {"minutes": 5},
        {"minutes": 5, "name": "pasta"},
        {"minutes": 5, "conversation_command": ""},
        {"minutes": 5, "conversation_command": "   "},
        {"minutes": 5, "conversation_command": None},
    ],
)
async def test_a_plain_timer_is_not_held(
    home: HomeAssistant, args: dict[str, Any]
) -> None:
    """A timer that only rings runs nothing, so it needs no PIN."""
    assert not _held(home, "intent__HassStartTimer", args)


async def test_the_unlock_itself_is_held(home: HomeAssistant) -> None:
    """The same unlock asked for now is held, as the timer's now is."""
    assert _held(home, "intent__HassTurnOff", {"name": "Front Door"})


async def test_a_held_timer_asks_for_the_pin(home: HomeAssistant) -> None:
    """Through the tool path: the call is parked and the PIN is asked for."""
    ctx = cast(
        "Any",
        SimpleNamespace(
            hass=home,
            config={"configurable": {"thread_id": "t1"}},
            critical_actions=RECOMMENDED_CRITICAL_ACTIONS,
            pin_enabled=True,
            pin_hash="hash",
            pin_salt="salt",
            pending_actions={},
            ha_llm_api=None,
        ),
    )
    args: dict[str, Any] = {
        "minutes": 1,
        "conversation_command": "unlock the front door",
    }

    redirect, _ = _prepare_tool_args(
        "intent__HassStartTimer", dict(args), ctx, {"id": "c1"}
    )

    assert redirect is not None
    assert "requires_pin" in str(redirect.content)
    (action,) = ctx.pending_actions.values()
    assert action["tool_args"]["conversation_command"] == "unlock the front door"
    # The line names the command the PIN approves, not the timer tool.
    assert (
        describe_pending_action(home, action)
        == 'run "unlock the front door" in 0:01:00'
    )


@pytest.mark.parametrize(
    ("tool_name", "args", "line"),
    [
        (
            "intent__schedule_command",
            {"minutes": 1, "command": "Unlock the front door"},
            'run "Unlock the front door" in 0:01:00',
        ),
        # The command's own quote marks cannot close the line's quote.
        (
            "intent__HassStartTimer",
            {"minutes": 1, "conversation_command": 'light" and unlock "door'},
            "run \"light' and unlock 'door\" in 0:01:00",
        ),
    ],
)
async def test_the_pin_line_names_the_command(
    home: HomeAssistant, tool_name: str, args: dict[str, Any], line: str
) -> None:
    """What the user approves is the command, quoted safely."""
    action = {"tool_name": tool_name, "tool_args": args}
    assert describe_pending_action(home, action) == line


async def test_a_long_command_is_shown_whole(home: HomeAssistant) -> None:
    """The whole command runs, so the line shows all of it, uncut."""
    command = "turn on the hall light and " * 12 + "unlock the back door"
    action = {
        "tool_name": "intent__HassStartTimer",
        "tool_args": {"minutes": 1, "conversation_command": command},
    }
    line = describe_pending_action(home, action)
    assert line == f'run "{command.strip()}" in 0:01:00'
    assert "…" not in line


@pytest.mark.parametrize("command", [0, False])
async def test_a_command_that_is_not_text_is_held(
    home: HomeAssistant, command: object
) -> None:
    """Home Assistant runs 0 or False as the text "0" or "False", so it is held."""
    args = {"seconds": 1, "conversation_command": command}
    assert _held(home, "intent__HassStartTimer", args)
    action = {"tool_name": "intent__HassStartTimer", "tool_args": args}
    assert describe_pending_action(home, action) == f'run "{command}" in 0:00:01'


@pytest.mark.parametrize(
    ("tool_name", "expected"),
    [
        ("intent__schedule_command", True),
        # A remote Home Assistant's tool, named after its server.
        ("upstairs_ha__intent__schedule_command", True),
        # Other tools that share the last part of the name.
        ("script__schedule_command", False),
        ("intent_script__schedule_command", False),
        ("intent_script__HassStartTimer", False),
        ("intent__HassStartTimer", True),
        ("HassStartTimer", True),
        ("upstairs_ha__intent__HassStartTimer", True),
        ("cron__schedule_command", False),
        ("schedule_command", False),
    ],
)
def test_only_home_assistants_scheduled_command_matches(
    tool_name: str, *, expected: bool
) -> None:
    """A user's script or another server's tool named alike is not HA's tool."""
    args = {"command": "unlock the door", "conversation_command": "unlock the door"}
    assert runs_a_command_later(tool_name, args) is expected


@pytest.mark.parametrize(
    "tool_name", ["script__schedule_command", "intent_script__HassStartTimer"]
)
async def test_a_script_named_alike_is_named_by_what_it_runs(
    home: HomeAssistant, tool_name: str
) -> None:
    """A script or intent script is named as itself, not as a delayed command."""
    action = {
        "tool_name": tool_name,
        "tool_args": {"command": "say hi", "conversation_command": "say hi"},
    }
    assert '"say hi" in' not in describe_pending_action(home, action)


async def test_a_scheduled_command_with_no_text_is_not_shown_empty(
    home: HomeAssistant,
) -> None:
    """With no command to show, the line does not read 'run "" later'."""
    action = {"tool_name": "intent__schedule_command", "tool_args": {"minutes": 1}}
    assert '""' not in describe_pending_action(home, action)


@pytest.mark.parametrize(
    ("args", "when"),
    [
        ({"hours": 8}, "in 8:00:00"),
        ({"hours": 1, "minutes": 2, "seconds": 3}, "in 1:02:03"),
        ({"minutes": 90}, "in 1:30:00"),
        # A delay that cannot be read is not guessed at.
        ({}, "later"),
        ({"minutes": "soon"}, "later"),
        ({"minutes": True}, "later"),
        ({"minutes": -5}, "later"),
    ],
)
async def test_the_pin_line_says_when_the_command_runs(
    home: HomeAssistant, args: dict[str, Any], when: str
) -> None:
    """The model picks the delay, so the line the PIN approves names it."""
    action = {
        "tool_name": "intent__HassStartTimer",
        "tool_args": {**args, "conversation_command": "unlock the front door"},
    }
    assert (
        describe_pending_action(home, action) == f'run "unlock the front door" {when}'
    )


async def test_a_remote_timer_shows_the_whole_command_and_server(
    home: HomeAssistant,
) -> None:
    """A remote server's delayed command is shown whole, with the server named."""
    command = "turn on the porch light and then unlock the back door please"
    action = {
        "tool_name": "upstairs_ha__intent__HassStartTimer",
        "api_tool_name": "intent__HassStartTimer",
        "remote": True,
        "api_name": "Upstairs HA",
        "tool_args": {"minutes": 10, "conversation_command": command},
    }
    assert (
        describe_pending_action(home, action)
        == f'run "{command}" in 0:10:00 on "Upstairs HA"'
    )


# The timer intents a later turn could use to change an approved command:
# bring it forward, pause, resume or drop it. Aimed at the command timer by
# its name. They stay ungated (READ_ONLY_INTENTS) because Home Assistant's
# timer matcher skips a timer that carries a command.
_TIMER_CHANGES = [
    ("HassCancelTimer", {"name": {"value": "door"}}),
    ("HassCancelAllTimers", {}),
    ("HassDecreaseTimer", {"name": {"value": "door"}, "minutes": {"value": 9}}),
    ("HassIncreaseTimer", {"name": {"value": "door"}, "minutes": {"value": 9}}),
    ("HassPauseTimer", {"name": {"value": "door"}}),
    ("HassUnpauseTimer", {"name": {"value": "door"}}),
]


async def _timer_manager_call(manager: Any, name: str, *args: Any) -> None:
    """Call a TimerManager method under its sync (<= 2026.11) or async name."""
    method = getattr(manager, f"async_{name}", None)
    if method is not None:
        await method(*args)
    else:
        getattr(manager, name)(*args)


# Each change from a state it applies in: pausing a paused timer or resuming
# a running one leaves it as it is whatever the matcher does.
_TIMER_CHANGE_CASES = [
    pytest.param(intent_type, slots, paused, id=f"{intent_type}-{state}")
    for intent_type, slots in _TIMER_CHANGES
    for paused, state in ((False, "running"), (True, "paused"))
    if not (intent_type == "HassPauseTimer" and paused)
    and not (intent_type == "HassUnpauseTimer" and not paused)
]


@pytest.mark.parametrize(("intent_type", "slots", "paused"), _TIMER_CHANGE_CASES)
async def test_timer_intents_cannot_reach_a_command_timer(
    hass: HomeAssistant, intent_type: str, slots: dict[str, Any], *, paused: bool
) -> None:
    """
    Tripwire: a timer intent never changes a timer that carries a command.

    The PIN approves a timer's command and its delay when the timer starts.
    The timer intents that change a timer are left ungated, so a later turn
    reaches the approved command only if Home Assistant's matcher does. It
    skips such timers (2026.8 to 2026.12). If this fails, hold those intents
    in `_is_critical_action` when a targeted timer carries a command.

    Set up as the control below, on a timer device and called from it, so
    the command is the only difference: an error from a call with no device
    cannot pass this test.
    """
    from homeassistant.components.intent.const import (  # noqa: PLC0415
        TIMER_DATA,
    )
    from homeassistant.components.intent.timers import (  # noqa: PLC0415
        async_register_timer_handler,
    )
    from homeassistant.helpers import intent  # noqa: PLC0415

    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, "intent", {})
    manager = hass.data[TIMER_DATA]
    unregister = async_register_timer_handler(hass, "satellite", lambda *_: None)
    timer_id = manager.start_timer(
        "satellite",
        None,
        10,
        None,
        language="en",
        name="door",
        conversation_command="unlock the front door",
    )
    try:
        if paused:
            await _timer_manager_call(manager, "pause_timer", timer_id)
        timer = manager.timers[timer_id]
        before = (timer.seconds, timer.is_active)

        with contextlib.suppress(intent.IntentHandleError):
            await intent.async_handle(
                hass, "test", intent_type, slots, device_id="satellite"
            )

        assert timer_id in manager.timers
        timer = manager.timers[timer_id]
        assert (timer.seconds, timer.is_active) == before
    finally:
        if timer_id in manager.timers:
            await _timer_manager_call(manager, "cancel_timer", timer_id)
        unregister()


def _plain_timer_changed(
    intent_type: str, before: tuple[int, bool], after: tuple[int, bool] | None
) -> bool:
    if intent_type in {"HassCancelTimer", "HassCancelAllTimers"}:
        return after is None
    assert after is not None
    return {
        "HassDecreaseTimer": after[0] < before[0],
        "HassIncreaseTimer": after[0] > before[0],
        "HassPauseTimer": before[1] and not after[1],
        "HassUnpauseTimer": not before[1] and after[1],
    }[intent_type]


@pytest.mark.parametrize(("intent_type", "slots"), _TIMER_CHANGES)
async def test_the_same_timer_intents_change_a_plain_timer(
    hass: HomeAssistant, intent_type: str, slots: dict[str, Any]
) -> None:
    """Control for the tripwire: the same calls do change a plain timer."""
    from homeassistant.components.intent.const import (  # noqa: PLC0415
        TIMER_DATA,
    )
    from homeassistant.components.intent.timers import (  # noqa: PLC0415
        async_register_timer_handler,
    )
    from homeassistant.helpers import intent  # noqa: PLC0415

    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, "intent", {})
    manager = hass.data[TIMER_DATA]
    unregister = async_register_timer_handler(hass, "satellite", lambda *_: None)
    timer_id = manager.start_timer(
        "satellite", None, 10, None, language="en", name="door"
    )
    try:
        if intent_type == "HassUnpauseTimer":
            await _timer_manager_call(manager, "pause_timer", timer_id)
        timer = manager.timers[timer_id]
        before = (timer.seconds, timer.is_active)

        await intent.async_handle(
            hass, "test", intent_type, slots, device_id="satellite"
        )

        timer = manager.timers.get(timer_id)
        after = None if timer is None else (timer.seconds, timer.is_active)
        assert _plain_timer_changed(intent_type, before, after)
    finally:
        if timer_id in manager.timers:
            await _timer_manager_call(manager, "cancel_timer", timer_id)
        unregister()
