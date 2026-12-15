# ruff: noqa: S101
"""
A provider that cannot be connected to turn after turn is tried last (#1027).

Within a turn the provider is tried once (test_unreachable_for_the_turn.py),
but the first call of every turn still waited out the 8 s connect timeout
on a sleeping Ollama server before its fallback answered.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from custom_components.home_generative_agent.core import (
    provider_stall as stall_module,
)
from custom_components.home_generative_agent.core.fallback import (
    CircuitBreaker,
    FallbackChatModel,
    FallbackVLM,
    ModelChainTimeoutError,
    skipping_unreachable_providers,
)
from custom_components.home_generative_agent.core.provider_stall import (
    UNREACHABLE_RETRY_S,
    UNREACHABLE_THRESHOLD,
    ProviderStallTracker,
    model_call_budget,
)


class _Reply:
    content = "ok"
    response_metadata: dict[str, Any] = {}  # noqa: RUF012
    tool_calls: list[Any] = []  # noqa: RUF012


def _tracker() -> ProviderStallTracker:
    return ProviderStallTracker(MagicMock(), MagicMock(), provider_name=str)


def _chain(
    tracker: ProviderStallTracker | None,
    wrapper: Any = FallbackChatModel,
    *,
    primary_error: Exception | None = None,
    breaker: CircuitBreaker | None = None,
) -> tuple[Any, AsyncMock, AsyncMock]:
    primary, fallback = AsyncMock(), AsyncMock()
    primary.ainvoke.side_effect = primary_error or httpx.ConnectTimeout("")
    fallback.ainvoke.return_value = _Reply()
    model = wrapper(
        chain=[(primary, "edge", "air"), (fallback, "edge", "mini")],
        circuit_breaker=breaker,
        stall_tracker=tracker,
    )
    return model, primary, fallback


def _lone(tracker: ProviderStallTracker, wrapper: Any = FallbackVLM) -> Any:
    primary = AsyncMock()
    primary.ainvoke.side_effect = httpx.ConnectTimeout("")
    return wrapper(chain=[(primary, "edge", "air")], stall_tracker=tracker), primary


async def _turn(model: Any, calls: int = 2) -> None:
    with skipping_unreachable_providers():
        for _ in range(calls):
            await model.ainvoke(["hi"])


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Return the tracker's clock, moved by writing to the list."""
    now = [1000.0]
    monkeypatch.setattr(stall_module, "monotonic", lambda: now[0])
    return now


@pytest.mark.parametrize("wrapper", [FallbackChatModel, FallbackVLM])
@pytest.mark.asyncio
async def test_a_sleeping_server_is_tried_last_after_three_turns(
    wrapper: Any, caplog: pytest.LogCaptureFixture
) -> None:
    tracker = _tracker()
    model, primary, fallback = _chain(tracker, wrapper)

    with caplog.at_level(logging.WARNING, logger=stall_module.__name__):
        for _ in range(UNREACHABLE_THRESHOLD):
            await _turn(model)
        assert primary.ainvoke.await_count == UNREACHABLE_THRESHOLD
        assert tracker.is_unreachable("air")

        for _ in range(4):
            await _turn(model)

    # No turn after the third waited on it.
    assert primary.ainvoke.await_count == UNREACHABLE_THRESHOLD
    assert fallback.ainvoke.await_count == (UNREACHABLE_THRESHOLD + 4) * 2
    warnings = [r for r in caplog.records if "could not be connected" in r.message]
    assert len(warnings) == 1
    # Never a stall: nothing skips the provider.
    assert not tracker.is_stalled("air")
    assert tracker.status() == []


@pytest.mark.asyncio
async def test_calls_outside_a_turn_count_too() -> None:
    """Camera analysis and Sentinel run outside a conversation turn."""
    tracker = _tracker()
    model, primary, _fallback = _chain(tracker, FallbackVLM)

    for _ in range(6):
        await model.ainvoke(["frame"])

    assert primary.ainvoke.await_count == UNREACHABLE_THRESHOLD


@pytest.mark.asyncio
async def test_it_is_tried_in_its_place_again_once_a_minute(
    clock: list[float],
) -> None:
    tracker = _tracker()
    model, primary, _fallback = _chain(tracker)
    for _ in range(UNREACHABLE_THRESHOLD):
        await model.ainvoke(["hi"])

    clock[0] += UNREACHABLE_RETRY_S - 1
    await model.ainvoke(["hi"])
    assert primary.ainvoke.await_count == UNREACHABLE_THRESHOLD

    clock[0] += 1
    await model.ainvoke(["hi"])
    assert primary.ainvoke.await_count == UNREACHABLE_THRESHOLD + 1
    # Still asleep: the wait starts anew after that one try.
    await model.ainvoke(["hi"])
    assert primary.ainvoke.await_count == UNREACHABLE_THRESHOLD + 1
    assert tracker.is_unreachable("air")


@pytest.mark.asyncio
async def test_an_answer_puts_it_back_in_its_place(
    clock: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    tracker = _tracker()
    model, primary, fallback = _chain(tracker)
    for _ in range(UNREACHABLE_THRESHOLD):
        await model.ainvoke(["hi"])

    clock[0] += UNREACHABLE_RETRY_S
    primary.ainvoke.side_effect = None
    primary.ainvoke.return_value = _Reply()
    before = fallback.ainvoke.await_count
    with caplog.at_level(logging.INFO, logger=stall_module.__name__):
        await model.ainvoke(["hi"])
        await model.ainvoke(["hi"])

    assert not tracker.is_unreachable("air")
    assert fallback.ainvoke.await_count == before
    assert any("connected to again" in r.message for r in caplog.records)

    # The count starts from nothing: two more failures do not move it.
    primary.ainvoke.side_effect = httpx.ConnectTimeout("")
    for _ in range(UNREACHABLE_THRESHOLD - 1):
        await model.ainvoke(["hi"])
    assert not tracker.is_unreachable("air")


@pytest.mark.asyncio
async def test_it_is_still_tried_when_the_fallback_cannot_answer() -> None:
    tracker = _tracker()
    model, primary, fallback = _chain(tracker)
    for _ in range(UNREACHABLE_THRESHOLD):
        await model.ainvoke(["hi"])

    # The server woke up, and the fallback went down.
    primary.ainvoke.side_effect = None
    primary.ainvoke.return_value = _Reply()
    fallback.ainvoke.side_effect = RuntimeError("Rate limit exceeded")
    result = await model.ainvoke(["hi"])

    assert result.content == "ok"
    assert not tracker.is_unreachable("air")


@pytest.mark.asyncio
async def test_a_lone_provider_in_another_feature_is_tried_on_every_call() -> None:
    """The same sleeping server alone in a chain is never skipped."""
    tracker = _tracker()
    chat, _primary, _fallback = _chain(tracker)
    camera, camera_primary = _lone(tracker)
    for _ in range(UNREACHABLE_THRESHOLD):
        await chat.ainvoke(["hi"])
    assert tracker.is_unreachable("air")

    for _ in range(3):
        with pytest.raises(httpx.ConnectTimeout):
            await camera.ainvoke(["frame"])

    assert camera_primary.ainvoke.await_count == 3


@pytest.mark.asyncio
async def test_a_network_blip_during_camera_analysis_refuses_no_chat_call() -> None:
    """
    What kept this out of #1026: a stall would have refused every call.

    The camera chain has only this provider. Three frames fail to connect,
    and chat, which has a fallback, is answered on every call.
    """
    tracker = _tracker()
    camera, _camera_primary = _lone(tracker)
    for _ in range(UNREACHABLE_THRESHOLD):
        with pytest.raises(httpx.ConnectTimeout):
            await camera.ainvoke(["frame"])
    assert tracker.is_unreachable("air")

    # The blip is over: the provider answers.
    chat, primary, fallback = _chain(tracker)
    primary.ainvoke.side_effect = None
    primary.ainvoke.return_value = _Reply()
    for _ in range(3):
        assert (await chat.ainvoke(["hi"])).content == "ok"
    assert fallback.ainvoke.await_count == 3

    # A lone chat chain is tried at once and clears it for everyone.
    lone_chat = FallbackChatModel(
        chain=[(primary, "edge", "air")], stall_tracker=tracker
    )
    assert (await lone_chat.ainvoke(["hi"])).content == "ok"
    assert not tracker.is_unreachable("air")
    await chat.ainvoke(["hi"])
    assert fallback.ainvoke.await_count == 3


@pytest.mark.asyncio
async def test_a_fallback_held_out_by_its_breaker_does_not_count_as_one() -> None:
    """With the fallback's breaker open the unreachable provider is tried."""
    tracker = _tracker()
    breaker = CircuitBreaker(threshold=1)
    model, primary, _fallback = _chain(tracker, breaker=None)
    for _ in range(UNREACHABLE_THRESHOLD):
        await model.ainvoke(["hi"])
    guarded = FallbackChatModel(
        chain=model.chain, circuit_breaker=breaker, stall_tracker=tracker
    )
    breaker.record_failure("mini")
    before = primary.ainvoke.await_count

    with pytest.raises(ModelChainTimeoutError):
        await guarded.ainvoke(["hi"])

    assert primary.ainvoke.await_count == before + 1


@pytest.mark.parametrize(
    "err",
    [httpx.ReadTimeout(""), RuntimeError("Rate limit exceeded"), TimeoutError()],
)
@pytest.mark.asyncio
async def test_a_provider_that_was_reached_is_not_counted(err: Exception) -> None:
    tracker = _tracker()
    model, primary, _fallback = _chain(tracker, primary_error=err)

    for _ in range(5):
        await model.ainvoke(["hi"])

    assert primary.ainvoke.await_count == 5
    assert not tracker.is_unreachable("air")


@pytest.mark.asyncio
async def test_a_chain_without_a_tracker_is_unchanged() -> None:
    model, primary, _fallback = _chain(None)

    for _ in range(5):
        await model.ainvoke(["hi"])

    assert primary.ainvoke.await_count == 5


@pytest.mark.asyncio
async def test_a_fallback_that_hangs_leaves_time_for_a_provider_that_is_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The held provider keeps its share of the caller's time (review).

    Another feature's failures put it last. It is back, and the fallback now
    ahead of it hangs: before #1027 it would have answered first.
    """
    monkeypatch.setattr(stall_module, "SPLIT_MIN_BUDGET_S", 0.1)
    tracker = _tracker()
    camera, _camera_primary = _lone(tracker)
    for _ in range(UNREACHABLE_THRESHOLD):
        with pytest.raises(httpx.ConnectTimeout):
            await camera.ainvoke(["frame"])
    model, primary, fallback = _chain(tracker)
    primary.ainvoke.side_effect = None
    primary.ainvoke.return_value = _Reply()

    async def _hang(*_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(60)

    fallback.ainvoke.side_effect = _hang

    with model_call_budget(0.4):
        result = await model.ainvoke(["hi"])

    assert result.content == "ok"
    assert fallback.ainvoke.await_count == 1
    assert not tracker.is_unreachable("air")


@pytest.mark.asyncio
async def test_an_attempt_that_began_before_it_answered_is_not_counted() -> None:
    """Old attempts failing after a newer answer do not hold it again."""
    tracker = _tracker()
    loop = asyncio.get_running_loop()
    for _ in range(UNREACHABLE_THRESHOLD):
        tracker.record_unreachable("air", started=loop.time())
    assert tracker.is_unreachable("air")
    began = loop.time()
    await asyncio.sleep(0.01)
    tracker.record_success("air")

    for _ in range(UNREACHABLE_THRESHOLD):
        tracker.record_unreachable("air", started=began)
    assert not tracker.is_unreachable("air")

    # Attempts begun since then count as before.
    for _ in range(UNREACHABLE_THRESHOLD):
        tracker.record_unreachable("air", started=loop.time())
    assert tracker.is_unreachable("air")


@pytest.mark.asyncio
async def test_calls_arriving_together_after_the_wait_send_one_try(
    clock: list[float],
) -> None:
    """One call tries the sleeping server in its place; the rest do not wait."""
    tracker = _tracker()
    model, primary, fallback = _chain(tracker)
    for _ in range(UNREACHABLE_THRESHOLD):
        await model.ainvoke(["hi"])
    clock[0] += UNREACHABLE_RETRY_S
    release = asyncio.Event()
    asleep = httpx.ConnectTimeout("")

    async def _asleep(*_args: Any, **_kwargs: Any) -> Any:
        await release.wait()
        raise asleep

    primary.ainvoke.side_effect = _asleep
    before = primary.ainvoke.await_count
    calls = [asyncio.create_task(model.ainvoke(["hi"])) for _ in range(6)]
    await asyncio.sleep(0.05)

    assert primary.ainvoke.await_count == before + 1
    release.set()
    assert all(r.content == "ok" for r in await asyncio.gather(*calls))
    assert fallback.ainvoke.await_count == UNREACHABLE_THRESHOLD + 6
