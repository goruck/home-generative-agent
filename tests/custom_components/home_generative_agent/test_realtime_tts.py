# ruff: noqa: S101
"""Tests for speech through OpenAI's Realtime API (core/realtime_tts.py)."""

from __future__ import annotations

import base64
import struct
from types import SimpleNamespace
from typing import Any

import pytest
from websockets.exceptions import InvalidStatus

from custom_components.home_generative_agent.core import realtime_tts
from custom_components.home_generative_agent.core.realtime_tts import (
    REALTIME_SAMPLE_RATE,
    RealtimeSpeech,
    RealtimeSpeechError,
    async_realtime_speech,
    is_silent,
    pcm16_wav,
    reader_input,
    reader_instructions,
)

LOUD = struct.pack("<4h", 0, 3000, -3000, 0)
QUIET = struct.pack("<4h", 0, 10, -10, 0)


def _delta(pcm: bytes) -> Any:
    return SimpleNamespace(
        type="response.output_audio.delta", delta=base64.b64encode(pcm).decode()
    )


def _done(status: str = "completed") -> Any:
    return SimpleNamespace(
        type="response.done", response=SimpleNamespace(status=status)
    )


class _FakeConnection:
    """One Realtime session: records what is sent, replays scripted events."""

    def __init__(self, events: list[Any], log: dict[str, Any]) -> None:
        self._events = events
        self._log = log
        self.session = SimpleNamespace(update=self._update)
        self.response = SimpleNamespace(create=self._create)

    async def _update(self, *, session: Any) -> None:
        self._log.setdefault("sessions", []).append(session)

    async def _create(self, *, response: Any) -> None:
        self._log.setdefault("responses", []).append(response)

    async def __aiter__(self) -> Any:
        for event in self._events:
            yield event


class _FakeClient:
    """Stand-in AsyncOpenAI: each connect() replays the next scripted session."""

    def __init__(self, sessions: list[list[Any] | Exception]) -> None:
        self._sessions = list(sessions)
        self.log: dict[str, Any] = {"connects": []}
        self.realtime = SimpleNamespace(connect=self._connect)

    def _connect(self, **kwargs: Any) -> Any:
        self.log["connects"].append(kwargs)
        script = self._sessions.pop(0)
        log = self.log

        class _Manager:
            async def __aenter__(self) -> _FakeConnection:
                if isinstance(script, Exception):
                    raise script
                return _FakeConnection(script, log)

            async def __aexit__(self, *_exc: object) -> None:
                return None

        return _Manager()


SPEECH = RealtimeSpeech(
    model="gpt-realtime-2.1-mini", voice="marin", speed=1.0, text="Hello there."
)


async def test_audio_deltas_come_back_as_one_24khz_wav() -> None:
    client = _FakeClient([[_delta(LOUD), _delta(LOUD), _done()]])
    audio = await async_realtime_speech(client, SPEECH)
    assert audio == pcm16_wav(LOUD + LOUD)
    rate = struct.unpack_from("<I", audio, 24)[0]
    assert rate == REALTIME_SAMPLE_RATE


async def test_one_out_of_band_response_reads_the_text() -> None:
    client = _FakeClient([[_delta(LOUD), _done()]])
    await async_realtime_speech(
        client,
        SPEECH._replace(voice="cedar", speed=1.25, style="calm and slow"),
    )
    (connect,) = client.log["connects"]
    assert connect["model"] == "gpt-realtime-2.1-mini"
    # HA's shared SSL context, not one built in the event loop.
    assert connect["websocket_connection_options"]["ssl"] is not None
    (session,) = client.log["sessions"]
    output = session["audio"]["output"]
    assert output["format"] == {"type": "audio/pcm", "rate": REALTIME_SAMPLE_RATE}
    assert output["voice"] == "cedar"
    assert output["speed"] == 1.25
    (response,) = client.log["responses"]
    assert response["conversation"] == "none"
    assert response["output_modalities"] == ["audio"]
    assert response["input"] == reader_input("Hello there.")
    assert response["input"][-1]["content"][0]["text"] == "Hello there."
    assert response["instructions"].endswith("calm and slow")


def test_examples_are_read_back_unchanged() -> None:
    """Each worked example: a user message, then the same words from the voice."""
    items = reader_input("Is the door locked?")
    pairs = list(zip(items[:-1:2], items[1:-1:2], strict=True))
    assert pairs
    for user, assistant in pairs:
        assert user["role"] == "user"
        assert assistant["role"] == "assistant"
        assert user["content"][0]["type"] == "input_text"
        assert assistant["content"][0]["type"] == "output_text"
        assert user["content"][0]["text"] == assistant["content"][0]["text"]


def test_no_style_keeps_the_plain_instructions() -> None:
    assert reader_instructions(None) == reader_instructions("   ")
    assert "word for word" in reader_instructions(None)


async def test_a_custom_voice_is_sent_as_an_id() -> None:
    client = _FakeClient([[_delta(LOUD), _done()]])
    await async_realtime_speech(client, SPEECH._replace(voice="voice_1234"))
    assert client.log["sessions"][0]["audio"]["output"]["voice"] == {"id": "voice_1234"}


async def test_a_silent_response_is_retried_once() -> None:
    client = _FakeClient([[_delta(QUIET), _done()], [_delta(LOUD), _done()]])
    audio = await async_realtime_speech(client, SPEECH)
    assert audio == pcm16_wav(LOUD)
    assert len(client.log["connects"]) == 2


async def test_two_silent_responses_are_an_error() -> None:
    client = _FakeClient([[_done()], [_delta(QUIET), _done()]])
    with pytest.raises(RealtimeSpeechError, match="no speech"):
        await async_realtime_speech(client, SPEECH)


async def test_an_error_event_is_an_error() -> None:
    error = SimpleNamespace(type="error", error=SimpleNamespace(message="bad voice"))
    client = _FakeClient([[error]])
    with pytest.raises(RealtimeSpeechError, match="bad voice") as caught:
        await async_realtime_speech(client, SPEECH)
    assert not caught.value.auth


async def test_a_failed_response_is_an_error() -> None:
    client = _FakeClient([[_delta(LOUD), _done("failed")]])
    with pytest.raises(RealtimeSpeechError, match="failed"):
        await async_realtime_speech(client, SPEECH)


@pytest.mark.parametrize(("status", "auth"), [(401, True), (403, True), (500, False)])
async def test_a_refused_connection_says_whether_the_key_was_rejected(
    status: int,
    auth: bool,  # noqa: FBT001
) -> None:
    refused = InvalidStatus(SimpleNamespace(status_code=status))  # type: ignore[arg-type]
    client = _FakeClient([refused])
    with pytest.raises(RealtimeSpeechError, match=str(status)) as caught:
        await async_realtime_speech(client, SPEECH)
    assert caught.value.auth is auth
    # Nothing from the handshake (its headers) is chained into the error.
    assert caught.value.__cause__ is None


async def test_a_dropped_connection_is_an_error() -> None:
    client = _FakeClient([OSError("reset")])
    with pytest.raises(RealtimeSpeechError, match="OSError"):
        await async_realtime_speech(client, SPEECH)


@pytest.mark.parametrize(
    ("samples", "silent"),
    [(b"", True), (b"\x01", True), (QUIET, True), (LOUD, False)],
)
def test_is_silent(samples: bytes, silent: bool) -> None:  # noqa: FBT001
    assert is_silent(samples) is silent


def test_module_attempts_are_bounded() -> None:
    assert realtime_tts._ATTEMPTS == 2
