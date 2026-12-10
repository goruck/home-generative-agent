# ruff: noqa: S101
"""Tests for speech through OpenAI's Realtime API (core/realtime_tts.py)."""

from __future__ import annotations

import asyncio
import base64
import logging
import struct
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from openai import OpenAIError
from websockets.exceptions import ConnectionClosedError, InvalidStatus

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

# In a session script: the server goes quiet, sending nothing more.
HANG = object()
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
            if event is HANG:
                await asyncio.Event().wait()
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
    client = _FakeClient([[error], [_delta(LOUD), _done()]])
    with pytest.raises(RealtimeSpeechError, match="bad voice") as caught:
        await async_realtime_speech(client, SPEECH)
    assert not caught.value.auth
    assert len(client.log["connects"]) == 1  # not retried


@pytest.mark.parametrize("status", ["failed", "incomplete", "cancelled", None])
async def test_a_response_that_did_not_complete_is_an_error(
    status: str | None,
) -> None:
    client = _FakeClient([[_delta(LOUD), _done(status)]])  # type: ignore[arg-type]
    with pytest.raises(RealtimeSpeechError, match=f"ended {status}"):
        await async_realtime_speech(client, SPEECH)


async def test_a_socket_closed_before_the_response_finished_is_an_error() -> None:
    """The SDK ends the loop quietly on a normal close: the audio may be cut off."""
    client = _FakeClient([[_delta(LOUD)], [_delta(LOUD), _done()]])
    with pytest.raises(RealtimeSpeechError, match="before the response finished"):
        await async_realtime_speech(client, SPEECH)
    assert len(client.log["connects"]) == 1


async def test_a_response_that_never_finishes_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(realtime_tts, "_ATTEMPT_TIMEOUT_S", 0.01)
    client = _FakeClient([[_delta(LOUD), HANG]])
    with pytest.raises(RealtimeSpeechError, match="did not finish") as caught:
        await async_realtime_speech(client, SPEECH)
    assert caught.value.__cause__ is None


@pytest.mark.parametrize(
    "event",
    [
        SimpleNamespace(type="response.output_audio.delta"),
        SimpleNamespace(type="response.output_audio.delta", delta="not base64!"),
    ],
)
async def test_malformed_audio_is_an_error(event: Any) -> None:
    client = _FakeClient([[event, _done()]])
    with pytest.raises(RealtimeSpeechError):
        await async_realtime_speech(client, SPEECH)


def test_the_websocket_never_logs_its_handshake_headers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """At debug, websockets logs every header, the API key among them."""
    caplog.set_level(logging.DEBUG)
    client = _FakeClient([[_delta(LOUD), _done()]])
    asyncio.run(async_realtime_speech(client, SPEECH))
    (connect,) = client.log["connects"]
    ws_logger = connect["websocket_connection_options"]["logger"]
    assert not ws_logger.isEnabledFor(logging.DEBUG)


def _refused(status: int, body: bytes = b"") -> InvalidStatus:
    return InvalidStatus(SimpleNamespace(status_code=status, body=body))  # type: ignore[arg-type]


@pytest.mark.parametrize(("status", "auth"), [(401, True), (403, False), (500, False)])
async def test_a_refused_connection_says_whether_the_key_was_rejected(
    status: int,
    auth: bool,  # noqa: FBT001
) -> None:
    """Only 401 is the key; a 403 is a project or region OpenAI does not allow."""
    client = _FakeClient([_refused(status)])
    with pytest.raises(RealtimeSpeechError, match=str(status)) as caught:
        await async_realtime_speech(client, SPEECH)
    assert caught.value.auth is auth
    # Nothing from the handshake (its headers) is chained into the error.
    assert caught.value.__cause__ is None


async def test_a_refusal_carries_openais_reason() -> None:
    body = b'{"error": {"message": "Project is not allowed to use this model."}}'
    client = _FakeClient([_refused(403, body)])
    with pytest.raises(RealtimeSpeechError) as caught:
        await async_realtime_speech(client, SPEECH)
    assert str(caught.value) == (
        "Realtime API refused the connection (HTTP 403): "
        "Project is not allowed to use this model."
    )


@pytest.mark.parametrize(
    ("status", "body"),
    [
        # OpenAI's 401 names the key it rejected, masked but for a few characters.
        (401, b'{"error": {"message": "Incorrect API key provided: sk-proj-ab**cd."}}'),
        (403, b'{"error": {"message": "Key sk-proj-abcdef is not allowed."}}'),
        (403, b"<html>Forbidden</html>"),
        (403, b'{"error": "flat"}'),
        (403, b"\xff\xfe"),
    ],
)
async def test_a_refusal_never_repeats_a_key_or_a_malformed_body(
    status: int, body: bytes
) -> None:
    client = _FakeClient([_refused(status, body)])
    with pytest.raises(RealtimeSpeechError) as caught:
        await async_realtime_speech(client, SPEECH)
    assert "sk-" not in str(caught.value)
    assert "<html>" not in str(caught.value)
    assert str(caught.value).startswith(
        f"Realtime API refused the connection (HTTP {status})"
    )


@pytest.mark.parametrize(
    "error",
    [
        OSError("reset"),
        OpenAIError("closed"),
        ConnectionClosedError(None, None),
        asyncio.IncompleteReadError(b"", 5),
        ValueError("ssl argument is incompatible with a ws:// URI"),
    ],
)
async def test_a_dropped_connection_is_an_error(error: Exception) -> None:
    client = _FakeClient([error])
    with pytest.raises(RealtimeSpeechError, match=type(error).__name__):
        await async_realtime_speech(client, SPEECH)


async def test_a_connect_timeout_is_a_connection_failure() -> None:
    """The websockets open_timeout raises TimeoutError well inside 60 s."""
    client = _FakeClient([TimeoutError()])
    with pytest.raises(RealtimeSpeechError, match="connection failed: TimeoutError"):
        await async_realtime_speech(client, SPEECH)


@pytest.mark.parametrize(
    ("samples", "silent"),
    [(b"", True), (b"\x01", True), (QUIET, True), (LOUD, False)],
)
def test_is_silent(samples: bytes, silent: bool) -> None:  # noqa: FBT001
    assert is_silent(samples) is silent


async def test_silence_is_retried_only_once() -> None:
    client = _FakeClient([[_delta(QUIET), _done()]] * 3)
    with pytest.raises(RealtimeSpeechError, match="no speech"):
        await async_realtime_speech(client, SPEECH)
    assert len(client.log["connects"]) == 2


def test_the_realtime_client_loads_with_the_platform() -> None:
    """
    A client's first Realtime call must not import or read files in the loop.

    Seen live: the SDK resolved its lazy ``openai.resources.realtime`` export
    with importlib, and read /etc/os-release and the Python binary for its
    platform headers, on the first request, and Home Assistant reported each
    as a blocking call. Loading the TTS platform must have done both already.
    """
    code = (
        "import sys, homeassistant\n"
        "import custom_components.home_generative_agent.tts\n"
        "import openai.resources.realtime as package\n"
        "from openai import _base_client\n"
        "from openai._version import __version__\n"
        "def refuse(*args, **kwargs): raise AssertionError('blocking call')\n"
        "_base_client.get_platform = refuse\n"
        "_base_client.get_architecture = refuse\n"
        "_base_client.platform_headers(__version__, platform=None)\n"
        "print('AsyncRealtime' in vars(package))"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip().splitlines()[-1] == "True"
