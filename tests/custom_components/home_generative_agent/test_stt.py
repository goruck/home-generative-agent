# ruff: noqa: S101
"""Tests for the OpenAI speech-to-text platform."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import datetime as dt
import json
import logging
import ssl
from datetime import timedelta
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest
from homeassistant.components import stt as ha_stt
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.entity_platform import EntityPlatform
from openai import Omit
from openai._models import FinalRequestOptions
from pytest_homeassistant.common import MockConfigEntry

from custom_components.home_generative_agent import stt as hga_stt
from custom_components.home_generative_agent.const import (
    CONF_STT_EXTRA_BODY,
    CONF_STT_LANGUAGE,
    CONF_STT_MODEL_NAME,
    CONF_STT_OPENAI_PROVIDER_ID,
    CONF_STT_PROMPT,
    CONF_STT_REQUEST_FORMAT,
    CONF_STT_RESPONSE_FORMAT,
    CONF_STT_TEMPERATURE,
    CONF_STT_TRANSLATE,
    DOMAIN,
    LOCAL_KEYLESS_API_KEY,
    RECOMMENDED_LOCAL_STT_MODEL,
    STT_REQUEST_FORMAT_JSON,
    SUBENTRY_TYPE_MODEL_PROVIDER,
    SUBENTRY_TYPE_STT_PROVIDER,
)
from custom_components.home_generative_agent.core import openai_endpoint
from custom_components.home_generative_agent.stt import HGASttEntity

if TYPE_CHECKING:
    from collections.abc import Mapping

    from homeassistant.core import HomeAssistant

AUDIO = b"\x00\x01" * 32


class _FakeSubentry:
    """
    Minimal stand-in for a Home Assistant config subentry.

    ``data`` is a read-only mapping like the real ``ConfigSubentry.data``, so a
    test cannot invalidate the cache by mutating the mapping in place — a way HA
    itself never updates a subentry.
    """

    def __init__(
        self, subentry_type: str, data: dict[str, Any], title: str = "STT"
    ) -> None:
        self.subentry_type = subentry_type
        self.data: Mapping[str, Any] = MappingProxyType(dict(data))
        self.title = title

    def reconfigure(self, data: dict[str, Any]) -> None:
        """
        Replace the whole data mapping, as ``async_update_subentry`` does.

        HA keeps the same ConfigSubentry object and swaps ``data`` wholesale via
        ``object.__setattr__`` (config_entries.py), so the entity's
        ``__init__``-captured subentry observes the new settings.
        """
        self.data = MappingProxyType(dict(data))


class _FakeEntry:
    """Minimal stand-in for a Home Assistant config entry."""

    def __init__(self, subentries: dict[str, _FakeSubentry]) -> None:
        self.entry_id = "entry_1"
        self.subentries = subentries


async def _stream(payload: bytes = AUDIO) -> Any:
    """Return an async iterator over a short audio payload."""

    async def _gen() -> Any:
        yield payload

    return _gen()


def _metadata(
    fmt: ha_stt.AudioFormats = ha_stt.AudioFormats.WAV,
    codec: ha_stt.AudioCodecs = ha_stt.AudioCodecs.PCM,
) -> ha_stt.SpeechMetadata:
    return ha_stt.SpeechMetadata(
        language="en-US",
        format=fmt,
        codec=codec,
        bit_rate=ha_stt.AudioBitRates.BITRATE_16,
        sample_rate=ha_stt.AudioSampleRates.SAMPLERATE_16000,
        channel=ha_stt.AudioChannels.CHANNEL_MONO,
    )


@pytest.fixture(autouse=True)
def _before_the_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the date: tests that save whisper-1 would change on 2027-02-25."""
    monkeypatch.setattr(hga_stt, "_today", lambda: dt.date(2026, 12, 11))


def _make_entity(
    settings: dict[str, Any] | None = None,
    model: dict[str, Any] | None = None,
    provider_settings: dict[str, Any] | None = None,
    provider_type: str = "openai",
) -> tuple[HGASttEntity, _FakeEntry]:
    """Build an STT entity backed by fake subentries."""
    subentries: dict[str, _FakeSubentry] = {
        "stt_1": _FakeSubentry(
            SUBENTRY_TYPE_STT_PROVIDER,
            {
                "provider_type": provider_type,
                "settings": settings if settings is not None else {"api_key": "key-1"},
                "model": model or {},
            },
        )
    }
    if provider_settings is not None:
        subentries["prov_1"] = _FakeSubentry(
            SUBENTRY_TYPE_MODEL_PROVIDER,
            {"settings": provider_settings},
            title="OpenAI",
        )
    entry = _FakeEntry(subentries)
    entity = HGASttEntity(cast("Any", entry), "stt_1")
    entity.hass = cast("Any", SimpleNamespace(config=SimpleNamespace(language="en")))
    entity.entity_id = "stt.hga_test"
    return entity, entry


def _no_network(request: httpx.Request) -> httpx.Response:
    """Fail loudly instead of letting a test reach the real API."""
    msg = f"test attempted a real network request: {request.method} {request.url}"
    raise AssertionError(msg)


@pytest.fixture
async def shared_httpx_client() -> Any:
    """
    Stand in for Home Assistant's shared httpx client.

    Wired to a transport that refuses every request, so a regression that builds
    a client on a path that should not cannot silently call api.openai.com.
    """
    client = httpx.AsyncClient(transport=httpx.MockTransport(_no_network))
    yield client
    await client.aclose()


@pytest.fixture
def patched_client(monkeypatch: pytest.MonkeyPatch, shared_httpx_client: Any) -> Any:
    """Patch get_async_client and count AsyncOpenAI constructions."""
    calls: dict[str, Any] = {"http_clients": [], "constructed": []}

    calls["kwargs"] = []

    def _fake_get_async_client(hass: Any) -> httpx.AsyncClient:
        calls["http_clients"].append(hass)
        return shared_httpx_client

    real_async_openai = openai_endpoint.AsyncOpenAI

    def _counting_async_openai(**kwargs: Any) -> Any:
        client = real_async_openai(**kwargs)
        calls["constructed"].append(client)
        calls["kwargs"].append(kwargs)
        return client

    monkeypatch.setattr(openai_endpoint, "get_async_client", _fake_get_async_client)
    monkeypatch.setattr(openai_endpoint, "AsyncOpenAI", _counting_async_openai)
    return calls


def _stub_responses(client: Any, responses: list[Any]) -> dict[str, list[Any]]:
    """Stub transcription/translation calls on a real OpenAI client object."""
    seen: dict[str, list[Any]] = {"transcriptions": [], "translations": [], "posts": []}
    queue = list(responses)

    async def _next() -> Any:
        result = queue.pop(0) if queue else SimpleNamespace(text="ok")
        if isinstance(result, Exception):
            raise result
        return result

    async def _transcribe(**kwargs: Any) -> Any:
        seen["transcriptions"].append(kwargs)
        return await _next()

    async def _translate(**kwargs: Any) -> Any:
        seen["translations"].append(kwargs)
        return await _next()

    async def _post(path: str, **kwargs: Any) -> Any:
        seen["posts"].append({"path": path, **kwargs})
        return await _next()

    client.audio.transcriptions.create = _transcribe
    client.audio.translations.create = _translate
    client.post = _post
    return seen


async def _run(
    entity: HGASttEntity,
    responses: list[Any],
    metadata: ha_stt.SpeechMetadata | None = None,
    payload: bytes = AUDIO,
) -> Any:
    """Run one stream, stubbing the client's network calls once it exists."""
    seen: dict[str, list[Any]] = {}
    original = entity._get_client

    def _wrapped(api_key: str, base_url: str | None = None) -> Any:
        client = original(api_key, base_url)
        seen.update(_stub_responses(client, responses))
        return client

    entity._get_client = _wrapped  # type: ignore[method-assign]
    try:
        result = await entity.async_process_audio_stream(
            metadata or _metadata(), await _stream(payload)
        )
    finally:
        # Delete rather than rebind, so the class method is not permanently
        # shadowed by an instance attribute holding a self-reference.
        with contextlib.suppress(AttributeError):
            object.__delattr__(entity, "_get_client")
    return result, seen


async def test_client_uses_shared_httpx_client(
    patched_client: Any, shared_httpx_client: Any
) -> None:
    """The SDK is given HA's shared httpx client instead of building its own."""
    entity, _ = _make_entity()
    result, _ = await _run(entity, [SimpleNamespace(text="hello")])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert result.text == "hello"
    assert patched_client["http_clients"] == [entity.hass]
    # Our contract: HA's client is handed to the SDK constructor.
    assert patched_client["kwargs"][0]["http_client"] is shared_httpx_client
    client = entity._clients.client
    assert client is not None
    # And the SDK honors it, so it never builds an SSL context of its own.
    assert client._client is shared_httpx_client


async def test_no_ssl_context_is_built_on_the_event_loop(
    patched_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Assert the reported #556 symptom directly, not a proxy for it.

    HA's blocking-call detector flagged ``load_verify_locations`` — the certifi
    bundle being read from disk on the event loop — because the SDK built its own
    SSL context per stream. Spy on the exact call the detector saw.
    """
    calls: list[Any] = []
    real_load = ssl.SSLContext.load_verify_locations

    def _spy(self: ssl.SSLContext, *args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return real_load(self, *args, **kwargs)

    monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", _spy)
    entity, _ = _make_entity()
    result, _ = await _run(entity, [SimpleNamespace(text="hello")])
    await _run(entity, [SimpleNamespace(text="again")])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert calls == []
    assert len(patched_client["constructed"]) == 1


async def test_client_does_not_retry(patched_client: Any) -> None:
    """One attempt per utterance: SDK retries would triple a timeout's silence."""
    entity, _ = _make_entity()
    await _run(entity, [SimpleNamespace(text="hello")])
    assert patched_client["kwargs"][0]["max_retries"] == 0


async def test_request_timeout_is_pinned_not_inherited(patched_client: Any) -> None:
    """
    The timeout must come from us, not from HA's shared client.

    The SDK adopts a supplied client's timeout only when it differs from the
    httpx default, so an unpinned client would silently retime every
    transcription if HA ever set one on the shared client.
    """
    entity, _ = _make_entity()
    await _run(entity, [SimpleNamespace(text="hello")])
    timeout = patched_client["kwargs"][0]["timeout"]
    assert timeout.read == hga_stt.STT_REQUEST_TIMEOUT_S
    assert timeout.connect == 5.0
    client = entity._clients.client
    assert client is not None
    assert client.timeout == timeout


async def test_shared_httpx_client_is_not_mutated(
    patched_client: Any, shared_httpx_client: Any
) -> None:
    """
    The SDK must not write OpenAI auth onto Home Assistant's shared client.

    The client is process-wide and shared with every other integration, so a
    leaked Authorization header would ride along on their requests.
    """
    headers_before = dict(shared_httpx_client.headers)
    entity, _ = _make_entity()
    await _run(entity, [SimpleNamespace(text="hello")])
    assert dict(shared_httpx_client.headers) == headers_before
    assert "authorization" not in {k.lower() for k in shared_httpx_client.headers}
    assert shared_httpx_client.auth is None
    assert patched_client["kwargs"][0]["api_key"] == "key-1"


@pytest.mark.usefixtures("patched_client")
async def test_real_request_path_sends_auth_without_touching_shared_client(
    shared_httpx_client: Any,
) -> None:
    """
    Drive the genuine SDK request path, not a stub.

    Every other test replaces ``audio.transcriptions.create``, so httpx never
    sends and the no-mutation checks only prove the *constructor* is clean. This
    one lets the SDK build and send a real request through MockTransport, which
    is the only place a request-time credential leak could appear.
    """
    seen: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"text": "transcribed"})

    shared_httpx_client._transport = httpx.MockTransport(_handler)
    headers_before = dict(shared_httpx_client.headers)

    entity, _ = _make_entity()
    result = await entity.async_process_audio_stream(_metadata(), await _stream())

    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert result.text == "transcribed"
    assert len(seen) == 1
    # The request carried our credential...
    assert seen[0].headers["authorization"] == "Bearer key-1"
    assert seen[0].url.host == "api.openai.com"
    # ...and none of it stuck to the client every other integration shares.
    assert dict(shared_httpx_client.headers) == headers_before
    assert "authorization" not in {k.lower() for k in shared_httpx_client.headers}
    assert shared_httpx_client.auth is None


@pytest.mark.usefixtures("patched_client")
async def test_client_construction_failure_returns_error_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A failure building the client fails the utterance, not the pipeline.

    Building the client now touches ``hass.data`` and the SDK constructor, so it
    sits inside the try. If it escaped, HA's assist pipeline would see an
    unhandled exception instead of a failed transcription.
    """

    def _boom(_hass: Any) -> Any:
        msg = "shared client unavailable"
        raise RuntimeError(msg)

    monkeypatch.setattr(openai_endpoint, "get_async_client", _boom)
    entity, _ = _make_entity()
    result = await entity.async_process_audio_stream(_metadata(), await _stream())
    assert result.result == ha_stt.SpeechResultState.ERROR
    assert result.text is None
    assert entity._clients.client is None


async def test_concurrent_streams_build_one_client(patched_client: Any) -> None:
    """
    Overlapping utterances must still share a single client.

    The invariant rests on ``_get_client`` being synchronous with no await
    between the cache check and the assignment. Making it async would silently
    reintroduce per-stream construction, so pin it here.
    """
    entity, _ = _make_entity()
    results = await asyncio.gather(
        _run(entity, [SimpleNamespace(text="one")]),
        _run(entity, [SimpleNamespace(text="two")]),
    )
    assert all(r[0].result == ha_stt.SpeechResultState.SUCCESS for r in results)
    assert len(patched_client["constructed"]) == 1
    assert len(patched_client["http_clients"]) == 1


async def test_client_reused_across_streams(patched_client: Any) -> None:
    """Repeated utterances reuse one client and one connection pool."""
    entity, _ = _make_entity()
    await _run(entity, [SimpleNamespace(text="one")])
    first = entity._clients.client
    assert first is not None
    await _run(entity, [SimpleNamespace(text="two")])
    assert entity._clients.client is first
    assert len(patched_client["constructed"]) == 1
    assert len(patched_client["http_clients"]) == 1


async def test_client_rebuilt_when_api_key_changes(patched_client: Any) -> None:
    """Reconfiguring the STT subentry key takes effect on the next stream."""
    entity, entry = _make_entity(settings={"api_key": "key-1"})
    await _run(entity, [SimpleNamespace(text="one")])
    first = entity._clients.client
    entry.subentries["stt_1"].reconfigure(
        {**entry.subentries["stt_1"].data, "settings": {"api_key": "key-2"}}
    )
    await _run(entity, [SimpleNamespace(text="two")])
    assert entity._clients.client is not first
    assert entity._clients.client is not None
    assert entity._clients.client.api_key == "key-2"
    assert len(patched_client["constructed"]) == 2


@pytest.mark.usefixtures("patched_client")
async def test_client_rebuilt_when_linked_provider_key_changes() -> None:
    """A key change on the linked model provider subentry invalidates the cache."""
    entity, entry = _make_entity(
        settings={CONF_STT_OPENAI_PROVIDER_ID: "prov_1"},
        provider_settings={"api_key": "prov-key-1"},
    )
    await _run(entity, [SimpleNamespace(text="one")])
    assert entity._clients.client is not None
    assert entity._clients.client.api_key == "prov-key-1"
    first = entity._clients.client
    entry.subentries["prov_1"].reconfigure({"settings": {"api_key": "prov-key-2"}})
    await _run(entity, [SimpleNamespace(text="two")])
    assert entity._clients.client is not first
    assert entity._clients.client is not None
    assert entity._clients.client.api_key == "prov-key-2"


@pytest.mark.usefixtures("patched_client")
async def test_request_payload_passes_model_settings() -> None:
    """Model settings are forwarded to the transcription request."""
    entity, _ = _make_entity(
        model={
            CONF_STT_MODEL_NAME: "whisper-1",
            CONF_STT_LANGUAGE: "cs",
            CONF_STT_PROMPT: "smart home",
            CONF_STT_TEMPERATURE: 0.2,
            CONF_STT_RESPONSE_FORMAT: "json",
        }
    )
    _, seen = await _run(entity, [SimpleNamespace(text="ahoj")])
    assert len(seen["transcriptions"]) == 1
    request = seen["transcriptions"][0]
    assert request["model"] == "whisper-1"
    assert request["language"] == "cs"
    assert request["prompt"] == "smart home"
    assert request["temperature"] == 0.2
    assert request["response_format"] == "json"
    assert request["file"].name == "audio.wav"


@pytest.mark.usefixtures("patched_client")
async def test_translate_uses_translations_for_whisper() -> None:
    """whisper-1 with translate enabled uses the translations endpoint."""
    entity, _ = _make_entity(
        model={CONF_STT_MODEL_NAME: "whisper-1", CONF_STT_TRANSLATE: True}
    )
    result, seen = await _run(entity, [SimpleNamespace(text="hello")])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert len(seen["translations"]) == 1
    assert not seen["transcriptions"]


@pytest.mark.usefixtures("patched_client")
async def test_translate_falls_back_to_transcription(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Non-whisper models fall back to transcription with a warning."""
    entity, _ = _make_entity(
        model={
            CONF_STT_MODEL_NAME: "gpt-4o-mini-transcribe",
            CONF_STT_TRANSLATE: True,
        }
    )
    result, seen = await _run(entity, [SimpleNamespace(text="hello")])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert len(seen["transcriptions"]) == 1
    assert not seen["translations"]
    assert "does not support translations" in caplog.text


OPENAI_URL = "https://api.openai.com/v1"
SWITCH_DAY = dt.date(2027, 2, 25)


@pytest.mark.usefixtures("patched_client")
@pytest.mark.parametrize(
    ("saved", "day", "sent"),
    [
        ("gpt-4o-mini-transcribe", SWITCH_DAY - timedelta(days=1), None),
        ("gpt-4o-mini-transcribe", SWITCH_DAY, "gpt-transcribe"),
        ("gpt-4o-transcribe", SWITCH_DAY, "gpt-transcribe"),
        ("whisper-1", dt.date(2028, 1, 1), "gpt-transcribe"),
        ("gpt-transcribe", dt.date(2028, 1, 1), None),
    ],
)
async def test_a_retired_openai_model_is_replaced_the_day_before(
    saved: str,
    day: dt.date,
    sent: str | None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A provider nobody reconfigured keeps transcribing; logged once."""
    monkeypatch.setattr(hga_stt, "_today", lambda: day)
    entity, _ = _make_entity(model={CONF_STT_MODEL_NAME: saved, CONF_STT_PROMPT: "hi"})
    for _ in range(2):
        result, seen = await _run(entity, [SimpleNamespace(text="hello")])
        assert result.result == ha_stt.SpeechResultState.SUCCESS
        assert seen["transcriptions"][0]["model"] == (sent or saved)
        assert seen["transcriptions"][0]["prompt"] == "hi"
    assert caplog.text.count("OpenAI shuts down") == (1 if sent else 0)


@pytest.mark.usefixtures("patched_client")
async def test_a_replaced_whisper_transcribes_instead_of_translating(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The translations endpoint and the timed formats end with whisper-1."""
    monkeypatch.setattr(hga_stt, "_today", lambda: SWITCH_DAY)
    entity, _ = _make_entity(
        model={
            CONF_STT_MODEL_NAME: "whisper-1",
            CONF_STT_TRANSLATE: True,
            CONF_STT_LANGUAGE: "de",
            CONF_STT_RESPONSE_FORMAT: "verbose_json",
        }
    )
    result, seen = await _run(entity, [SimpleNamespace(text="hallo")])
    assert result.text == "hallo"
    assert not seen["translations"]
    request = seen["transcriptions"][0]
    assert request["model"] == "gpt-transcribe"
    assert request["response_format"] == "text"
    assert "does not support translations" in caplog.text


@pytest.mark.usefixtures("patched_client")
@pytest.mark.parametrize(
    ("base_url", "sent_model", "sent_format"),
    [
        (OPENAI_URL, "gpt-transcribe", "text"),
        ("http://speaches.local:8000/v1", "whisper-1", "srt"),
    ],
)
async def test_a_local_provider_is_replaced_only_at_openai(
    base_url: str, sent_model: str, sent_format: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local servers alias "whisper-1" to a model of their own."""
    monkeypatch.setattr(hga_stt, "_today", lambda: SWITCH_DAY)
    entity, _ = _make_entity(
        settings={"base_url": base_url, "api_key": "k"},
        model={CONF_STT_MODEL_NAME: "whisper-1", CONF_STT_RESPONSE_FORMAT: "srt"},
        provider_type="local",
    )
    _, seen = await _run(entity, [SimpleNamespace(text="hello")])
    assert seen["transcriptions"][0]["model"] == sent_model
    assert seen["transcriptions"][0]["response_format"] == sent_format


@pytest.mark.usefixtures("patched_client")
@pytest.mark.parametrize(
    ("model", "saved", "sent"),
    [
        ("gpt-transcribe", "verbose_json", "text"),
        ("gpt-4o-mini-transcribe", "vtt", "text"),
        ("gpt-transcribe", "json", "json"),
        ("whisper-1", "srt", "srt"),
    ],
)
async def test_openai_is_sent_a_response_format_the_model_has(
    model: str, saved: str, sent: str
) -> None:
    """OpenAI answers 400 to the timed formats on any model but whisper-1."""
    entity, _ = _make_entity(
        model={CONF_STT_MODEL_NAME: model, CONF_STT_RESPONSE_FORMAT: saved}
    )
    _, seen = await _run(entity, [SimpleNamespace(text="hello")])
    assert seen["transcriptions"][0]["response_format"] == sent


@pytest.mark.usefixtures("patched_client")
@pytest.mark.parametrize(
    ("provider_type", "base_url", "saved", "sent"),
    [
        ("openai", None, "en-US", "en"),
        ("openai", None, "pt_BR", "pt"),
        ("openai", None, "de", "de"),
        ("local", OPENAI_URL, "en-US", "en"),
        ("local", "http://speaches.local:8000/v1", "en-US", "en-US"),
    ],
)
async def test_openai_is_sent_a_language_without_its_region(
    provider_type: str, base_url: str | None, saved: str, sent: str
) -> None:
    """OpenAI answers 400 to a region code; other servers get what was saved."""
    entity, _ = _make_entity(
        settings={"base_url": base_url, "api_key": "k"},
        model={CONF_STT_MODEL_NAME: "gpt-transcribe", CONF_STT_LANGUAGE: saved},
        provider_type=provider_type,
    )
    _, seen = await _run(entity, [SimpleNamespace(text="hello")])
    assert seen["transcriptions"][0]["language"] == sent


@pytest.mark.usefixtures("patched_client")
@pytest.mark.parametrize(
    ("saved", "translate", "sent"),
    [
        ("whisper-1", True, None),
        ("whisper-1", False, "de"),
        ("gpt-4o-transcribe", True, "de"),
    ],
)
async def test_the_switch_drops_a_language_translation_never_sent(
    saved: str,
    translate: bool,  # noqa: FBT001
    sent: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Translating ignored the saved language, so it may not be the one spoken."""
    monkeypatch.setattr(hga_stt, "_today", lambda: SWITCH_DAY)
    entity, _ = _make_entity(
        model={
            CONF_STT_MODEL_NAME: saved,
            CONF_STT_TRANSLATE: translate,
            CONF_STT_LANGUAGE: "de-DE",
        }
    )
    _, seen = await _run(entity, [SimpleNamespace(text="hallo")])
    assert seen["transcriptions"][0].get("language") == sent


@pytest.mark.usefixtures("patched_client")
async def test_plain_string_response_is_accepted() -> None:
    """A raw text response body still yields a successful result."""
    entity, _ = _make_entity()
    result, _ = await _run(entity, ["plain text"])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert result.text == "plain text"


@pytest.mark.usefixtures("patched_client")
async def test_authentication_error_returns_error() -> None:
    """Authentication failures are logged and reported as an error result."""
    entity, _ = _make_entity()
    error = hga_stt.AuthenticationError(
        "bad key",
        response=httpx.Response(  # pyright: ignore[reportArgumentType]  # httpx vs openai 3's httpx2
            401, request=httpx.Request("POST", "https://api.openai.com")
        ),
        body=None,
    )
    result, _ = await _run(entity, [error])
    assert result.result == ha_stt.SpeechResultState.ERROR
    assert result.text is None


@pytest.mark.usefixtures("patched_client")
async def test_openai_error_returns_error() -> None:
    """Generic OpenAI errors are logged and reported as an error result."""
    entity, _ = _make_entity()
    result, _ = await _run(entity, [hga_stt.OpenAIError("boom")])
    assert result.result == ha_stt.SpeechResultState.ERROR
    assert result.text is None


@pytest.mark.usefixtures("patched_client")
async def test_missing_text_in_response_is_error() -> None:
    """A response without text is reported as an error result."""
    entity, _ = _make_entity()
    result, _ = await _run(entity, [SimpleNamespace(text="")])
    assert result.result == ha_stt.SpeechResultState.ERROR
    assert result.text is None


async def test_empty_audio_builds_no_client(patched_client: Any) -> None:
    """The empty-audio guard returns before any client is constructed."""
    entity, _ = _make_entity()

    async def _empty() -> Any:
        return
        yield b""  # pragma: no cover

    result = await entity.async_process_audio_stream(_metadata(), _empty())
    assert result.result == ha_stt.SpeechResultState.ERROR
    assert entity._clients.client is None
    assert not patched_client["constructed"]
    assert not patched_client["http_clients"]


async def test_missing_api_key_builds_no_client(patched_client: Any) -> None:
    """A missing API key returns before any client is constructed."""
    entity, _ = _make_entity(settings={})
    result = await entity.async_process_audio_stream(_metadata(), await _stream())
    assert result.result == ha_stt.SpeechResultState.ERROR
    assert entity._clients.client is None
    assert not patched_client["constructed"]
    assert not patched_client["http_clients"]


async def test_non_openai_provider_builds_no_client(patched_client: Any) -> None:
    """Non-OpenAI providers are not handled by this entity."""
    entity, _ = _make_entity(provider_type="whisper")
    result = await entity.async_process_audio_stream(_metadata(), await _stream())
    assert result.result == ha_stt.SpeechResultState.ERROR
    assert entity._clients.client is None
    assert not patched_client["constructed"]
    assert not patched_client["http_clients"]


@pytest.mark.usefixtures("patched_client")
async def test_unexpected_error_returns_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A non-OpenAI exception is caught, logged and reported as an error."""
    entity, _ = _make_entity()
    result, _ = await _run(entity, [RuntimeError("kaboom")])
    assert result.result == ha_stt.SpeechResultState.ERROR
    assert result.text is None
    assert "Unexpected error during STT processing" in caplog.text


@pytest.mark.usefixtures("patched_client")
async def test_dict_response_text_is_accepted() -> None:
    """A mapping response body still yields a successful result."""
    entity, _ = _make_entity()
    result, _ = await _run(entity, [{"text": "from dict"}])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert result.text == "from dict"


@pytest.mark.usefixtures("patched_client")
async def test_existing_wav_audio_is_not_rewrapped() -> None:
    """Audio that already carries a RIFF/WAVE header is uploaded untouched."""
    payload = b"RIFF\x00\x00\x00\x00WAVE" + AUDIO
    entity, _ = _make_entity()
    _, seen = await _run(entity, [SimpleNamespace(text="ok")], payload=payload)
    request = seen["transcriptions"][0]
    assert request["file"].getvalue() == payload
    assert request["file"].name == "audio.wav"


@pytest.mark.usefixtures("patched_client")
async def test_non_pcm_audio_skips_wav_wrapping() -> None:
    """OGG/OPUS audio keeps its own container and extension."""
    entity, _ = _make_entity()
    _, seen = await _run(
        entity,
        [SimpleNamespace(text="ok")],
        metadata=_metadata(ha_stt.AudioFormats.OGG, ha_stt.AudioCodecs.OPUS),
    )
    request = seen["transcriptions"][0]
    assert request["file"].getvalue() == AUDIO
    assert request["file"].name == "audio.ogg"


@pytest.mark.usefixtures("patched_client")
async def test_missing_provider_subentry_falls_back_to_settings_key() -> None:
    """A dangling provider link falls back to the STT subentry's own key."""
    entity, _ = _make_entity(
        settings={CONF_STT_OPENAI_PROVIDER_ID: "gone", "api_key": "fallback-key"}
    )
    result, _ = await _run(entity, [SimpleNamespace(text="ok")])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert entity._clients.client is not None
    assert entity._clients.client.api_key == "fallback-key"


@pytest.mark.usefixtures("patched_client")
async def test_wrong_provider_subentry_type_falls_back_to_settings_key() -> None:
    """A link pointing at a non-model-provider subentry is ignored."""
    entity, entry = _make_entity(
        settings={CONF_STT_OPENAI_PROVIDER_ID: "prov_1", "api_key": "fallback-key"},
        provider_settings={"api_key": "prov-key-1"},
    )
    entry.subentries["prov_1"].subentry_type = SUBENTRY_TYPE_STT_PROVIDER
    result, _ = await _run(entity, [SimpleNamespace(text="ok")])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert entity._clients.client is not None
    assert entity._clients.client.api_key == "fallback-key"


async def test_linked_provider_without_key_builds_no_client(
    patched_client: Any,
) -> None:
    """A linked provider with no key short-circuits before any client is built."""
    entity, _ = _make_entity(
        settings={CONF_STT_OPENAI_PROVIDER_ID: "prov_1", "api_key": "unused-key"},
        provider_settings={},
    )
    result = await entity.async_process_audio_stream(_metadata(), await _stream())
    assert result.result == ha_stt.SpeechResultState.ERROR
    assert entity._clients.client is None
    assert not patched_client["constructed"]
    assert not patched_client["http_clients"]


async def test_client_reused_when_key_value_unchanged(patched_client: Any) -> None:
    """
    The cache is keyed on the key's value, not on string identity.

    A config-entry reload rehydrates subentry data from JSON, so the key arrives
    as a fresh string object. An identity comparison would miss on every
    utterance and rebuild a client per stream — the churn #556 exists to remove.
    Built at runtime because CPython interns equal literals within a module,
    which would make this test pass against an identity comparison.
    """
    entity, entry = _make_entity(settings={"api_key": "key-1"})
    await _run(entity, [SimpleNamespace(text="one")])
    first = entity._clients.client
    assert first is not None
    # A literal here would be interned and defeat the point of this test.
    reloaded = "".join(["key", "-", "1"])  # noqa: FLY002
    assert reloaded == "key-1"
    cache_key = entity._clients.cache_key
    assert cache_key is not None
    assert reloaded is not cache_key[0]
    entry.subentries["stt_1"].reconfigure(
        {**entry.subentries["stt_1"].data, "settings": {"api_key": reloaded}}
    )
    await _run(entity, [SimpleNamespace(text="two")])
    assert entity._clients.client is first
    assert len(patched_client["constructed"]) == 1


async def test_stream_to_bytes_prefers_ha_helper_when_awaitable() -> None:
    """
    The HA helper wins over the fallbacks when it returns an awaitable.

    Installed HA has no ``async_stream_to_bytes``, so this compat branch is dead
    in CI today and would silently rot until the release that adds the helper.
    """

    async def _helper(stream: Any) -> bytes:  # noqa: ARG001
        return b"from-helper"

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hga_stt.stt, "async_stream_to_bytes", _helper, raising=False)
        assert await hga_stt._stream_to_bytes(await _stream()) == b"from-helper"


async def test_stream_to_bytes_accepts_sync_helper_result() -> None:
    """The same helper returning bytes directly is used without awaiting."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            hga_stt.stt,
            "async_stream_to_bytes",
            lambda _stream: b"sync-bytes",
            raising=False,
        )
        assert await hga_stt._stream_to_bytes(await _stream()) == b"sync-bytes"


async def test_stream_to_bytes_reads_sync_and_coroutine_read_objects() -> None:
    """Objects exposing ``read()`` are supported, sync or coroutine."""

    class _SyncRead:
        def read(self) -> bytes:
            return b"sync-read"

    class _AsyncRead:
        async def _payload(self) -> bytes:
            return b"async-read"

        def read(self) -> Any:
            return self._payload()

    assert await hga_stt._stream_to_bytes(_SyncRead()) == b"sync-read"
    assert await hga_stt._stream_to_bytes(_AsyncRead()) == b"async-read"


async def test_stream_to_bytes_returns_empty_for_unknown_stream() -> None:
    """An object with none of the three interfaces yields the empty-audio guard."""
    assert await hga_stt._stream_to_bytes(object()) == b""


LOCAL_BASE_URL = "http://ollama-box:8000/v1"


def _make_local_entity(
    settings: dict[str, Any] | None = None,
    model: dict[str, Any] | None = None,
) -> tuple[HGASttEntity, _FakeEntry]:
    """Build a local-provider STT entity with a keyless server by default."""
    return _make_entity(
        settings=settings if settings is not None else {"base_url": LOCAL_BASE_URL},
        model=model,
        provider_type="local",
    )


async def test_local_provider_builds_client_with_base_url(
    patched_client: Any,
) -> None:
    """A keyless local provider gets the placeholder key and sends no auth header."""
    entity, _ = _make_local_entity()
    result, seen = await _run(entity, [SimpleNamespace(text="hello")])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert result.text == "hello"
    assert len(patched_client["kwargs"]) == 1
    kwargs = patched_client["kwargs"][0]
    assert kwargs["base_url"] == LOCAL_BASE_URL
    # openai>=2.45 (HA 2026.8+) raises "Missing credentials" on an empty
    # api_key, so the constructor must always get a non-empty placeholder.
    assert kwargs["api_key"] == LOCAL_KEYLESS_API_KEY
    assert LOCAL_KEYLESS_API_KEY
    assert len(seen["transcriptions"]) == 1
    # The flow validated the endpoint without an Authorization header; runtime
    # must match, or servers that reject unknown bearer tokens 401 every
    # utterance after a setup that passed. Prove it on the real request the
    # installed SDK would send, not on the marker alone.
    extra_headers = seen["transcriptions"][0]["extra_headers"]
    assert isinstance(extra_headers["Authorization"], Omit)
    built = patched_client["constructed"][0]._build_request(
        FinalRequestOptions(
            method="post", url="/audio/transcriptions", headers=extra_headers
        )
    )
    assert "authorization" not in built.headers


async def test_local_provider_uses_configured_key(patched_client: Any) -> None:
    """A configured key on a local provider wins over the placeholder."""
    entity, _ = _make_local_entity(
        settings={"base_url": LOCAL_BASE_URL, "api_key": "local-key"}
    )
    _, seen = await _run(entity, [SimpleNamespace(text="hello")])
    assert patched_client["kwargs"][0]["api_key"] == "local-key"
    # A configured key must reach the wire as a bearer token: the keyless
    # header strip applies only to the placeholder.
    assert "extra_headers" not in seen["transcriptions"][0]
    assert patched_client["constructed"][0].auth_headers == {
        "Authorization": "Bearer local-key"
    }


async def test_local_provider_missing_base_url_builds_no_client(
    patched_client: Any,
) -> None:
    """A local provider without a base URL fails the utterance, not the pipeline."""
    entity, _ = _make_local_entity(settings={})
    result, _ = await _run(entity, [SimpleNamespace(text="hello")])
    assert result.result == ha_stt.SpeechResultState.ERROR
    assert result.text is None
    assert patched_client["constructed"] == []


async def test_client_rebuilt_when_base_url_changes(patched_client: Any) -> None:
    """Repointing a local subentry at a new server takes effect on the next stream."""
    entity, entry = _make_local_entity()
    await _run(entity, [SimpleNamespace(text="one")])
    first = entity._clients.client
    assert first is not None
    entry.subentries["stt_1"].reconfigure(
        {
            **entry.subentries["stt_1"].data,
            "settings": {"base_url": "http://other-box:8000/v1"},
        }
    )
    await _run(entity, [SimpleNamespace(text="two")])
    assert entity._clients.client is not first
    assert len(patched_client["constructed"]) == 2
    assert patched_client["kwargs"][1]["base_url"] == "http://other-box:8000/v1"


async def test_local_client_reused_across_streams(patched_client: Any) -> None:
    """An unchanged local configuration reuses one client across utterances."""
    entity, _ = _make_local_entity()
    await _run(entity, [SimpleNamespace(text="one")])
    await _run(entity, [SimpleNamespace(text="two")])
    assert len(patched_client["constructed"]) == 1


@pytest.mark.usefixtures("patched_client")
async def test_local_default_model_is_local_recommendation() -> None:
    """With no model configured, a local provider requests the local default."""
    entity, _ = _make_local_entity(model={})
    _, seen = await _run(entity, [SimpleNamespace(text="hello")])
    assert seen["transcriptions"][0]["model"] == RECOMMENDED_LOCAL_STT_MODEL


@pytest.mark.usefixtures("patched_client")
async def test_local_translate_uses_translations_for_whisper_models() -> None:
    """Local servers serve translations for all whisper models, not just whisper-1."""
    entity, _ = _make_local_entity(
        model={
            CONF_STT_MODEL_NAME: "Systran/faster-whisper-large-v3",
            CONF_STT_TRANSLATE: True,
        },
    )
    result, seen = await _run(entity, [SimpleNamespace(text="hola")])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert len(seen["translations"]) == 1
    assert seen["transcriptions"] == []


@pytest.mark.usefixtures("patched_client")
async def test_translate_drops_language_from_translations_request() -> None:
    """
    The translations endpoint has no ``language`` parameter.

    ``Translations.create`` in the SDK is keyword-only without ``language``
    (output is always English), so forwarding the configured language would
    raise a TypeError inside the catch-all and fail every utterance for a
    translate+language configuration.
    """
    entity, _ = _make_local_entity(
        model={
            CONF_STT_MODEL_NAME: "Systran/faster-whisper-large-v3",
            CONF_STT_TRANSLATE: True,
            CONF_STT_LANGUAGE: "en",
        },
    )
    result, seen = await _run(entity, [SimpleNamespace(text="hola")])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert len(seen["translations"]) == 1
    assert "language" not in seen["translations"][0]


@pytest.mark.usefixtures("patched_client")
async def test_openai_whisper1_translate_drops_language() -> None:
    """The OpenAI whisper-1 translations path drops ``language`` too."""
    entity, _ = _make_entity(
        model={
            CONF_STT_MODEL_NAME: "whisper-1",
            CONF_STT_TRANSLATE: True,
            CONF_STT_LANGUAGE: "de",
        },
    )
    result, seen = await _run(entity, [SimpleNamespace(text="hello")])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert len(seen["translations"]) == 1
    assert "language" not in seen["translations"][0]


@pytest.mark.usefixtures("patched_client")
async def test_local_translate_non_whisper_falls_back_to_transcription() -> None:
    """
    A local non-whisper model degrades to transcription like the OpenAI path.

    Local servers only expose /audio/translations for whisper models; routing a
    Parakeet-style model there would 404 and fail the utterance instead of
    returning untranslated text.
    """
    entity, _ = _make_local_entity(
        model={
            CONF_STT_MODEL_NAME: "nvidia/parakeet-tdt-0.6b",
            CONF_STT_TRANSLATE: True,
        },
    )
    result, seen = await _run(entity, [SimpleNamespace(text="hola")])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert seen["translations"] == []
    assert len(seen["transcriptions"]) == 1


# --- Extra request body and the JSON request format (issue #610) -------------
#
# OpenRouter's multipart endpoint is an OpenAI compatibility layer whose
# documented field list is file/model/language/temperature/response_format/
# timestamp_granularities, so `provider.options` (keyword biasing, diarization)
# is unreachable there no matter how extra_body is serialized. These lock the
# JSON request format that does carry it.

PHRASE_BIAS = {
    "provider": {"options": {"azure": {"phraseList": {"phrases": ["Réaltín"]}}}}
}


@pytest.mark.usefixtures("patched_client")
async def test_extra_body_is_forwarded_on_the_multipart_request() -> None:
    """A configured extra body rides along on the normal multipart call."""
    entity, _ = _make_local_entity(
        model={
            CONF_STT_MODEL_NAME: "whisper-1",
            CONF_STT_EXTRA_BODY: {"hotwords": "Frigate"},
        }
    )
    _, seen = await _run(entity, [SimpleNamespace(text="ok")])
    assert len(seen["transcriptions"]) == 1
    assert seen["transcriptions"][0]["extra_body"] == {"hotwords": "Frigate"}
    assert not seen["posts"]


@pytest.mark.usefixtures("patched_client")
async def test_empty_extra_body_adds_no_key() -> None:
    """No configured extra body means no extra_body key at all."""
    entity, _ = _make_local_entity(model={CONF_STT_MODEL_NAME: "whisper-1"})
    _, seen = await _run(entity, [SimpleNamespace(text="ok")])
    assert "extra_body" not in seen["transcriptions"][0]


@pytest.mark.usefixtures("patched_client")
async def test_json_request_format_posts_base64_audio() -> None:
    """The JSON format posts the audio base64-encoded, not as a form file."""
    entity, _ = _make_local_entity(
        model={
            CONF_STT_MODEL_NAME: "microsoft/mai-transcribe-2",
            CONF_STT_LANGUAGE: "en",
            CONF_STT_TEMPERATURE: 0.2,
            CONF_STT_RESPONSE_FORMAT: "json",
            CONF_STT_REQUEST_FORMAT: STT_REQUEST_FORMAT_JSON,
            CONF_STT_EXTRA_BODY: PHRASE_BIAS,
        }
    )
    result, seen = await _run(entity, [{"text": "Turn off Réaltín's light."}])

    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert result.text == "Turn off Réaltín's light."
    # The multipart resource method was never touched.
    assert not seen["transcriptions"]
    assert not seen["translations"]
    assert len(seen["posts"]) == 1

    post = seen["posts"][0]
    assert post["path"] == "/audio/transcriptions"
    body = post["body"]
    assert body["model"] == "microsoft/mai-transcribe-2"
    assert body["language"] == "en"
    assert body["temperature"] == 0.2
    assert body["response_format"] == "json"
    # The provider block survives verbatim — this is the whole point of #610.
    assert body["provider"] == PHRASE_BIAS["provider"]
    # And the audio is the real WAV-wrapped payload, base64-encoded.
    assert body["input_audio"]["format"] == "wav"
    decoded = base64.b64decode(body["input_audio"]["data"])
    assert decoded[:4] == b"RIFF"
    assert AUDIO in decoded


@pytest.mark.usefixtures("patched_client")
async def test_json_request_format_omits_the_prompt() -> None:
    """The JSON shape has no prompt field, so a configured one is not sent."""
    entity, _ = _make_local_entity(
        model={
            CONF_STT_MODEL_NAME: "microsoft/mai-transcribe-2",
            CONF_STT_PROMPT: "smart home",
            CONF_STT_REQUEST_FORMAT: STT_REQUEST_FORMAT_JSON,
        }
    )
    _, seen = await _run(entity, [{"text": "ok"}])
    assert "prompt" not in seen["posts"][0]["body"]


_UNSENT_PROMPT = "has a Prompt set, but the JSON request format"


@pytest.mark.usefixtures("patched_client")
async def test_json_request_format_logs_the_unsent_prompt_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A prompt that is not sent is said in the log, once per entity (#968)."""
    entity, _ = _make_local_entity(
        model={
            CONF_STT_MODEL_NAME: "microsoft/mai-transcribe-2",
            CONF_STT_PROMPT: "smart home",
            CONF_STT_REQUEST_FORMAT: STT_REQUEST_FORMAT_JSON,
        }
    )
    with caplog.at_level(logging.WARNING):
        await _run(entity, [{"text": "ok"}])
        await _run(entity, [{"text": "ok"}])

    assert caplog.text.count(_UNSENT_PROMPT) == 1


@pytest.mark.usefixtures("patched_client")
@pytest.mark.parametrize(
    "model",
    [
        # JSON format, no prompt: nothing is being dropped.
        {CONF_STT_REQUEST_FORMAT: STT_REQUEST_FORMAT_JSON},
        # Multipart with a prompt: it is sent, whatever the server does with it.
        {CONF_STT_PROMPT: "smart home"},
    ],
)
async def test_no_unsent_prompt_log_when_nothing_is_dropped(
    model: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    """The log line is only for a prompt set together with the JSON format."""
    entity, _ = _make_local_entity(
        model={CONF_STT_MODEL_NAME: "microsoft/mai-transcribe-2", **model}
    )
    reply: Any = (
        {"text": "ok"}
        if CONF_STT_REQUEST_FORMAT in model
        else SimpleNamespace(text="ok")
    )
    with caplog.at_level(logging.INFO):
        await _run(entity, [reply])

    assert _UNSENT_PROMPT not in caplog.text


@pytest.mark.usefixtures("patched_client")
async def test_json_request_format_extra_body_is_merged_last() -> None:
    """Extra body overrides a built field, as documented."""
    entity, _ = _make_local_entity(
        model={
            CONF_STT_MODEL_NAME: "microsoft/mai-transcribe-2",
            CONF_STT_RESPONSE_FORMAT: "json",
            CONF_STT_REQUEST_FORMAT: STT_REQUEST_FORMAT_JSON,
            CONF_STT_EXTRA_BODY: {"response_format": "verbose_json"},
        }
    )
    _, seen = await _run(entity, [{"text": "ok"}])
    assert seen["posts"][0]["body"]["response_format"] == "verbose_json"


@pytest.mark.usefixtures("patched_client")
async def test_json_request_format_strips_auth_for_a_keyless_server() -> None:
    """The keyless rule reaches the raw post path too, not just the SDK method."""
    entity, _ = _make_local_entity(
        model={
            CONF_STT_MODEL_NAME: "whisper-1",
            CONF_STT_REQUEST_FORMAT: STT_REQUEST_FORMAT_JSON,
        }
    )
    _, seen = await _run(entity, [{"text": "ok"}])
    headers = seen["posts"][0]["options"]["headers"]
    assert isinstance(headers["Authorization"], Omit)


@pytest.mark.usefixtures("patched_client")
async def test_json_request_format_keeps_auth_for_a_keyed_server() -> None:
    """A configured key means no header override, so the SDK sends the bearer."""
    entity, _ = _make_local_entity(
        settings={"base_url": LOCAL_BASE_URL, "api_key": "or-key"},
        model={
            CONF_STT_MODEL_NAME: "whisper-1",
            CONF_STT_REQUEST_FORMAT: STT_REQUEST_FORMAT_JSON,
        },
    )
    _, seen = await _run(entity, [{"text": "ok"}])
    assert seen["posts"][0]["options"] == {}


@pytest.mark.usefixtures("patched_client")
async def test_json_request_format_falls_back_from_translate(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Translate degrades to transcription: the JSON shape has no such endpoint."""
    entity, _ = _make_local_entity(
        model={
            CONF_STT_MODEL_NAME: "whisper-1",
            CONF_STT_TRANSLATE: True,
            CONF_STT_REQUEST_FORMAT: STT_REQUEST_FORMAT_JSON,
        }
    )
    result, seen = await _run(entity, [{"text": "ok"}])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert not seen["translations"]
    assert len(seen["posts"]) == 1
    assert seen["posts"][0]["path"] == "/audio/transcriptions"
    assert "no translations endpoint" in caplog.text


@pytest.mark.usefixtures("patched_client")
async def test_json_request_format_missing_text_is_an_error() -> None:
    """A JSON body without text fails the utterance like any other response."""
    entity, _ = _make_local_entity(
        model={
            CONF_STT_MODEL_NAME: "whisper-1",
            CONF_STT_REQUEST_FORMAT: STT_REQUEST_FORMAT_JSON,
        }
    )
    result, _ = await _run(entity, [{"usage": {"seconds": 8}}])
    assert result.result == ha_stt.SpeechResultState.ERROR
    assert result.text is None


@pytest.mark.usefixtures("patched_client")
async def test_json_request_format_on_the_real_sdk_path(
    shared_httpx_client: Any,
) -> None:
    """
    Drive the genuine SDK post path, not a stub.

    The stubbed tests above prove what HGA hands the SDK; only this one proves
    what the SDK then puts on the wire — a JSON content type with the provider
    block intact, which is exactly what the multipart path could not do.
    """
    seen: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"text": "Turn off Réaltín's light."})

    shared_httpx_client._transport = httpx.MockTransport(_handler)

    entity, _ = _make_local_entity(
        settings={"base_url": LOCAL_BASE_URL, "api_key": "or-key"},
        model={
            CONF_STT_MODEL_NAME: "microsoft/mai-transcribe-2",
            CONF_STT_REQUEST_FORMAT: STT_REQUEST_FORMAT_JSON,
            CONF_STT_EXTRA_BODY: PHRASE_BIAS,
        },
    )
    result = await entity.async_process_audio_stream(_metadata(), await _stream())

    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert result.text == "Turn off Réaltín's light."
    assert len(seen) == 1
    request = seen[0]
    assert request.url.path.endswith("/audio/transcriptions")
    assert request.headers["content-type"] == "application/json"
    assert request.headers["authorization"] == "Bearer or-key"
    sent = json.loads(request.content)
    assert sent["provider"] == PHRASE_BIAS["provider"]
    assert base64.b64decode(sent["input_audio"]["data"])[:4] == b"RIFF"


@pytest.mark.usefixtures("patched_client")
async def test_json_request_format_ignored_for_an_openai_subentry() -> None:
    """
    The local-only rule is enforced at runtime, not just in the flow.

    The flow never writes this combination, but hand-edited or migrated
    storage can hold it, and posting base64 JSON to api.openai.com would fail
    every utterance.
    """
    entity, _ = _make_entity(
        model={
            CONF_STT_MODEL_NAME: "whisper-1",
            CONF_STT_REQUEST_FORMAT: STT_REQUEST_FORMAT_JSON,
        }
    )
    result, seen = await _run(entity, [SimpleNamespace(text="hello")])
    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert not seen["posts"]
    assert len(seen["transcriptions"]) == 1


@pytest.mark.usefixtures("patched_client")
async def test_json_request_format_on_the_real_sdk_path_keyless(
    shared_httpx_client: Any,
) -> None:
    """
    A keyless local server gets no Authorization header on the raw post path.

    The other keyless assertions check what HGA hands the SDK; only this one
    checks what leaves, so an SDK change to how ``Omit`` is honored in request
    options cannot regress the keyless wire shape silently.
    """
    seen: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"text": "ok"})

    shared_httpx_client._transport = httpx.MockTransport(_handler)

    entity, _ = _make_local_entity(
        model={
            CONF_STT_MODEL_NAME: "whisper-1",
            CONF_STT_REQUEST_FORMAT: STT_REQUEST_FORMAT_JSON,
        }
    )
    result = await entity.async_process_audio_stream(_metadata(), await _stream())

    assert result.result == ha_stt.SpeechResultState.SUCCESS
    assert len(seen) == 1
    assert "authorization" not in {k.lower() for k in seen[0].headers}
    # The constructor placeholder must not reach the wire by any other route.
    assert LOCAL_KEYLESS_API_KEY not in seen[0].headers.get("authorization", "")
    assert LOCAL_KEYLESS_API_KEY.encode() not in seen[0].content


async def _setup_stt_platform(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    """Run the STT platform's setup for ``entry`` on a real entity platform."""
    platform = EntityPlatform(
        hass=hass,
        logger=logging.getLogger(__name__),
        domain=ha_stt.DOMAIN,
        platform_name=DOMAIN,
        platform=cast("Any", hga_stt),
        scan_interval=timedelta(seconds=30),
        entity_namespace=None,
    )
    assert await platform.async_setup_entry(entry)
    await hass.async_block_till_done()


def _stt_entry(hass: HomeAssistant) -> MockConfigEntry:
    """Build an entry with one STT subentry and one model provider subentry."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_STT_PROVIDER,
                "subentry_id": "stt_1",
                "title": "Whisper",
                "unique_id": None,
                "data": {"provider_type": "openai", "settings": {}, "model": {}},
            },
            {
                "subentry_type": SUBENTRY_TYPE_MODEL_PROVIDER,
                "subentry_id": "prov_1",
                "title": "OpenAI",
                "unique_id": None,
                "data": {"settings": {}},
            },
        ],
    )
    entry.add_to_hass(hass)
    return entry


async def test_setup_entry_binds_each_stt_entity_to_its_subentry(
    hass: HomeAssistant,
) -> None:
    """Only STT subentries produce entities, each listed under its subentry (#967)."""
    entry = _stt_entry(hass)

    await _setup_stt_platform(hass, entry)

    registry = er.async_get(hass)
    entries = er.async_entries_for_config_entry(registry, entry.entry_id)
    assert [(e.unique_id, e.config_subentry_id) for e in entries] == [
        (f"{entry.entry_id}_stt_1", "stt_1")
    ]


async def test_an_stt_entity_registered_unbound_is_bound_on_load(
    hass: HomeAssistant,
) -> None:
    """An entity created before the binding gets it on the next load (#967)."""
    entry = _stt_entry(hass)
    registry = er.async_get(hass)
    old = registry.async_get_or_create(
        ha_stt.DOMAIN,
        DOMAIN,
        f"{entry.entry_id}_stt_1",
        config_entry=entry,
    )
    assert old.config_subentry_id is None

    await _setup_stt_platform(hass, entry)

    bound = registry.async_get(old.entity_id)
    assert bound is not None
    assert bound.config_subentry_id == "stt_1"


async def test_deleting_the_stt_subentry_removes_its_entity(
    hass: HomeAssistant,
) -> None:
    """No orphaned registry entry is left after the subentry is deleted (#967)."""
    entry = _stt_entry(hass)
    await _setup_stt_platform(hass, entry)
    registry = er.async_get(hass)
    (stt_entity,) = er.async_entries_for_config_entry(registry, entry.entry_id)

    hass.config_entries.async_remove_subentry(entry, "stt_1")
    await hass.async_block_till_done()

    assert registry.async_get(stt_entity.entity_id) is None
