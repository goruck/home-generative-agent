# ruff: noqa: S101
"""Unit tests for core/utils.py — openai_compatible validation helpers."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr

from custom_components.home_generative_agent.const import (
    ANTHROPIC_THINKING_MAX_BUDGET,
    ANTHROPIC_THINKING_MIN_BUDGET,
    ANTHROPIC_THINKING_RESPONSE_TOKENS,
    CONF_OLLAMA_CHAT_URL,
    CONF_OLLAMA_URL,
    GEMINI_3_RECOMMENDED_TEMPERATURE,
    GEMINI_AUTO_ROUTED_MODELS,
    MODEL_CATEGORY_SPECS,
)
from custom_components.home_generative_agent.core import utils as utils_mod
from custom_components.home_generative_agent.core.utils import (
    CannotConnectError,
    InvalidAuthError,
    anthropic_healthy,
    configured_ollama_urls,
    extract_final,
    gemini_sampling_configurable,
    gemini_served_model,
    is_gemini_3_or_later,
    normalize_openai_compatible_base_url,
    normalized_ollama_url,
    ollama_healthy,
    openai_compatible_healthy,
    reasoning_field,
    redact_url,
    thinking_configurable,
    validate_anthropic_key,
    validate_ollama_url,
    validate_openai_compatible_url,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

# ---------------------------------------------------------------------------
# extract_final tests
# ---------------------------------------------------------------------------


def test_extract_final_strips_think_block() -> None:
    assert extract_final("<think>reasoning</think>answer") == "answer"


# The reply seen on Ollama qwen3.8 with thinking off (#1017): the template put
# <think> in the prompt, so the output holds only the close.
_BARE_CLOSE_REPLY = (
    "I don't see a thermostat for the living room in this home.\n"
    "</think>\n\n"
    "There isn't a living room thermostat in this home.\n"
)


@pytest.mark.parametrize("collapse", [True, False])
def test_extract_final_drops_reasoning_before_a_bare_close(*, collapse: bool) -> None:
    final = extract_final(_BARE_CLOSE_REPLY, collapse_whitespace=collapse)
    assert final == "There isn't a living room thermostat in this home."


def test_extract_final_bare_close_then_a_full_block() -> None:
    assert extract_final("plan</think>Yes. <think>more</think>Done.") == "Yes. Done."


def test_extract_final_keeps_a_close_after_a_full_block() -> None:
    """Only a close with no <think> before it ends prompt-opened reasoning."""
    assert extract_final("<think>a</think>Answer") == "Answer"


def test_extract_final_no_max_chars_returns_full() -> None:
    text = "word " * 50
    assert extract_final(text.strip()) == text.strip()


def test_extract_final_max_chars_fits_exactly() -> None:
    assert extract_final("hello world", max_chars=11) == "hello world"


def test_extract_final_max_chars_truncates_at_word_boundary() -> None:
    # 20 chars would cut mid-word in "boundary"
    result = extract_final("truncate at word boundary here", max_chars=20)
    assert result == "truncate at word"
    assert len(result) <= 20


def test_extract_final_max_chars_no_space_falls_back_to_hard_cut() -> None:
    result = extract_final("superlongwordwithoutspaces", max_chars=10)
    assert len(result) <= 10


def test_extract_final_list_of_text_blocks_joins_text() -> None:
    blocks: list[Any] = [
        {"type": "text", "text": "hello"},
        {"type": "text", "text": "world"},
    ]
    assert extract_final(blocks) == "hello world"


def test_extract_final_list_filters_non_text_entries() -> None:
    blocks: list[Any] = [
        {"type": "tool_use", "id": "abc"},
        {"type": "text", "text": "answer"},
        "bare string",
        42,
    ]
    assert extract_final(blocks) == "answer"


def test_extract_final_empty_list_returns_empty_string() -> None:
    assert extract_final([]) == ""


def test_extract_final_collapses_whitespace_by_default() -> None:
    # The notification/summary callers want one line of text.
    assert extract_final("line one\n\nline two") == "line one line two"


def test_extract_final_no_collapse_preserves_newlines() -> None:
    # Issue #628: the agent path must keep markdown formatting intact.
    text = "Heading:\n\n1. first\n2. second"
    assert extract_final(text, collapse_whitespace=False) == text


def test_extract_final_no_collapse_still_strips_think_and_edges() -> None:
    raw = "<think>reasoning</think>\n\nfirst\nsecond\n"
    assert extract_final(raw, collapse_whitespace=False) == "first\nsecond"


def test_extract_final_no_collapse_max_chars_cuts_at_newline() -> None:
    result = extract_final(
        "first line\nsecond line", max_chars=14, collapse_whitespace=False
    )
    assert result == "first line"


def test_extract_final_no_collapse_keeps_trailing_newline() -> None:
    # Most models end a reply with a newline; stripping it alone was enough to
    # make the streamed and graph-state copies differ (issue #628).
    assert extract_final("Reply text.\n", collapse_whitespace=False) == "Reply text.\n"


def test_extract_final_no_collapse_keeps_leading_indent() -> None:
    text = "    indented code block\nmore"
    assert extract_final(text, collapse_whitespace=False) == text


def test_extract_final_no_collapse_strips_only_think_residue() -> None:
    # A removed <think> block leaves whitespace behind that the model never
    # emitted, so that case still strips.
    assert extract_final("<think>r</think>\n\nAnswer\n", collapse_whitespace=False) == (
        "Answer"
    )


def test_extract_final_no_collapse_joins_blocks_without_separator() -> None:
    # The streaming path emits one delta per content block and HA concatenates
    # them with no separator, so the agent copy must join the same way.
    blocks: list[Any] = [
        {"type": "thinking", "thinking": "hm"},
        {"type": "text", "text": "Hello"},
        {"type": "text", "text": " world"},
    ]
    assert extract_final(blocks, collapse_whitespace=False) == "Hello world"


def test_extract_final_no_collapse_max_chars_leaves_no_dangling_whitespace() -> None:
    assert (
        extract_final(
            "para one\n\nsecond para", max_chars=12, collapse_whitespace=False
        )
        == "para one"
    )
    assert (
        extract_final("line\t \tnext word", max_chars=10, collapse_whitespace=False)
        == "line"
    )


# ---------------------------------------------------------------------------
# Fake HTTP helpers
# ---------------------------------------------------------------------------

HTTP_OK = 200
HTTP_BAD_REQUEST = 400
HTTP_UNAUTHORIZED = 401
HTTP_NOT_FOUND = 404
HTTP_METHOD_NOT_ALLOWED = 405
HTTP_UNPROCESSABLE = 422
HTTP_SERVER_ERROR = 503


# What a real OpenAI-compatible server answers at /v1/models.
CATALOG_BODY: Any = {"object": "list", "data": [{"id": "some-model"}]}
# What a single-page app's catch-all answers there (Open WebUI, issue #653).
HTML_BODY = "<!doctype html><html><body>Open WebUI</body></html>"


class _FakeResponse:
    """Minimal httpx.Response stand-in."""

    def __init__(self, status_code: int, body: Any = None) -> None:
        self.status_code = status_code
        self._body = CATALOG_BODY if body is None else body

    def json(self) -> Any:
        """Parse like httpx does — a non-JSON body raises ValueError."""
        if isinstance(self._body, str):
            # httpx raises json.JSONDecodeError, which subclasses ValueError —
            # the type the code under test catches. TypeError would not be hit.
            msg = "Expecting value"
            raise ValueError(msg)  # noqa: TRY004
        return self._body


class _FakeClient:
    """Async HTTP client that records calls and returns a canned response."""

    def __init__(
        self,
        *,
        status_code: int = HTTP_OK,
        exc: Exception | None = None,
        post_status_code: int | None = None,
        post_exc: Exception | None = None,
        body: Any = None,
    ) -> None:
        self.status_code = status_code
        self.exc = exc
        self.body = body
        self.post_status_code = post_status_code
        self.post_exc = post_exc
        self.last_url: str | None = None
        self.last_headers: dict[str, str] = {}
        self.post_url: str | None = None
        self.post_headers: dict[str, str] = {}
        self.post_json: Any = None
        self.post_calls = 0

    async def get(
        self, url: str, headers: dict[str, str] | None = None, **_: Any
    ) -> _FakeResponse:
        self.last_url = url
        self.last_headers = dict(headers or {})
        if self.exc is not None:
            raise self.exc
        return _FakeResponse(self.status_code, self.body)

    async def post(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        json: Any = None,
        **_: Any,
    ) -> _FakeResponse:
        self.post_calls += 1
        self.post_url = url
        self.post_headers = dict(headers or {})
        self.post_json = json
        if self.post_exc is not None:
            raise self.post_exc
        return _FakeResponse(self.post_status_code or HTTP_OK)


# ---------------------------------------------------------------------------
# normalize_openai_compatible_base_url tests
# ---------------------------------------------------------------------------


def test_normalize_base_url_appends_v1() -> None:
    """A bare host:port URL gains the /v1 prefix the OpenAI SDK expects."""
    result = normalize_openai_compatible_base_url("http://localhost:8080")
    assert result == "http://localhost:8080/v1"


def test_normalize_base_url_keeps_existing_v1() -> None:
    """A URL already ending in /v1 is not doubled."""
    result = normalize_openai_compatible_base_url("http://localhost:8080/v1")
    assert result == "http://localhost:8080/v1"


def test_normalize_base_url_strips_trailing_slash() -> None:
    """Trailing slashes are removed before appending /v1."""
    result = normalize_openai_compatible_base_url("http://localhost:8080/")
    assert result == "http://localhost:8080/v1"
    result = normalize_openai_compatible_base_url("http://localhost:8080/v1/")
    assert result == "http://localhost:8080/v1"


def test_normalize_base_url_adds_scheme() -> None:
    """A URL without a scheme gains http://."""
    result = normalize_openai_compatible_base_url("localhost:8080")
    assert result == "http://localhost:8080/v1"


def test_normalize_base_url_preserves_path_prefix() -> None:
    """A reverse-proxy path prefix is preserved with /v1 appended."""
    result = normalize_openai_compatible_base_url("http://myhost/llm")
    assert result == "http://myhost/llm/v1"


# ---------------------------------------------------------------------------
# validate_openai_compatible_url tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_validate_openai_compatible_url_empty_raises(hass: HomeAssistant) -> None:
    """Empty base_url immediately raises CannotConnectError without any network call."""
    with pytest.raises(CannotConnectError):
        await validate_openai_compatible_url(hass, "")


@pytest.mark.asyncio
async def test_validate_openai_compatible_url_success_no_key(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """200 response with no api_key succeeds and omits Authorization header."""
    client = _FakeClient(status_code=HTTP_OK)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    await validate_openai_compatible_url(hass, "http://localhost:8000")

    assert client.last_url == "http://localhost:8000/v1/models"
    assert "Authorization" not in client.last_headers


@pytest.mark.asyncio
async def test_validate_openai_compatible_url_accepts_v1_suffix(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A base URL entered with /v1 probes /v1/models, not /v1/v1/models."""
    client = _FakeClient(status_code=HTTP_OK)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    await validate_openai_compatible_url(hass, "http://localhost:8000/v1")

    assert client.last_url == "http://localhost:8000/v1/models"


@pytest.mark.asyncio
async def test_validate_openai_compatible_url_sends_bearer_token(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When api_key is provided the Authorization header is included."""
    client = _FakeClient(status_code=HTTP_OK)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    await validate_openai_compatible_url(hass, "http://localhost:8000/", "sk-test")

    assert client.last_headers.get("Authorization") == "Bearer sk-test"


@pytest.mark.asyncio
async def test_validate_openai_compatible_url_none_key_omits_header(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """api_key='none' (the sentinel default) must not send an Authorization header."""
    client = _FakeClient(status_code=HTTP_OK)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    await validate_openai_compatible_url(hass, "http://localhost:8000", "none")

    assert "Authorization" not in client.last_headers


@pytest.mark.asyncio
async def test_validate_openai_compatible_url_network_error(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """httpx.RequestError is re-raised as CannotConnectError."""
    request = httpx.Request("GET", "http://localhost:8000/v1/models")
    client = _FakeClient(exc=httpx.ConnectError("refused", request=request))
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    with pytest.raises(CannotConnectError):
        await validate_openai_compatible_url(hass, "http://localhost:8000")


@pytest.mark.asyncio
async def test_validate_openai_compatible_url_401_raises_invalid_auth(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP 401 is mapped to InvalidAuthError."""
    client = _FakeClient(status_code=HTTP_UNAUTHORIZED)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    with pytest.raises(InvalidAuthError):
        await validate_openai_compatible_url(hass, "http://localhost:8000", "bad-key")


@pytest.mark.asyncio
async def test_validate_openai_compatible_url_5xx_raises_cannot_connect(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP 5xx is mapped to CannotConnectError."""
    client = _FakeClient(status_code=HTTP_SERVER_ERROR)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    with pytest.raises(CannotConnectError):
        await validate_openai_compatible_url(hass, "http://localhost:8000")


# ---------------------------------------------------------------------------
# capability-probe fallback tests (issue #648: TTS-only servers have no
# /v1/models catalog)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_capability_probe_accepts_catalog_404(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 404 catalog plus a served speech route validates (Chatterbox-TTS)."""
    client = _FakeClient(
        status_code=HTTP_NOT_FOUND, post_status_code=HTTP_UNPROCESSABLE
    )
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    await validate_openai_compatible_url(
        hass, "http://localhost:8004", capability_path="/audio/speech"
    )

    assert client.post_url == "http://localhost:8004/v1/audio/speech"
    assert client.post_json == {}


@pytest.mark.asyncio
async def test_capability_probe_not_run_when_catalog_succeeds(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server with a catalog is validated by it alone — no second request."""
    client = _FakeClient(status_code=HTTP_OK)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    await validate_openai_compatible_url(
        hass, "http://localhost:8004", capability_path="/audio/speech"
    )

    assert client.post_calls == 0


@pytest.mark.asyncio
async def test_capability_probe_route_absent_raises_cannot_connect(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A URL serving neither the catalog nor the route is still rejected."""
    client = _FakeClient(status_code=HTTP_NOT_FOUND, post_status_code=HTTP_NOT_FOUND)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    with pytest.raises(CannotConnectError):
        await validate_openai_compatible_url(
            hass, "http://localhost:8004", capability_path="/audio/speech"
        )


@pytest.mark.asyncio
async def test_capability_probe_405_means_route_absent(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """405 on the POST probe means nothing serves that route here."""
    client = _FakeClient(
        status_code=HTTP_NOT_FOUND, post_status_code=HTTP_METHOD_NOT_ALLOWED
    )
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    with pytest.raises(CannotConnectError):
        await validate_openai_compatible_url(
            hass, "http://localhost:8004", capability_path="/audio/speech"
        )


@pytest.mark.asyncio
async def test_capability_probe_400_means_route_present(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The empty probe body is rejected by a working route — that is a pass."""
    client = _FakeClient(
        status_code=HTTP_SERVER_ERROR, post_status_code=HTTP_BAD_REQUEST
    )
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    await validate_openai_compatible_url(
        hass, "http://localhost:8004", capability_path="/audio/speech"
    )


@pytest.mark.asyncio
async def test_capability_probe_401_raises_invalid_auth(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key the route rejects is reported as bad auth, not as unreachable."""
    client = _FakeClient(status_code=HTTP_NOT_FOUND, post_status_code=HTTP_UNAUTHORIZED)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    with pytest.raises(InvalidAuthError):
        await validate_openai_compatible_url(
            hass,
            "http://localhost:8004",
            "bad-key",
            capability_path="/audio/speech",
        )

    assert client.post_headers.get("Authorization") == "Bearer bad-key"


@pytest.mark.asyncio
async def test_capability_probe_skipped_on_catalog_401(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A catalog that rejects the key is final — the probe cannot overturn it."""
    client = _FakeClient(status_code=HTTP_UNAUTHORIZED, post_status_code=HTTP_OK)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    with pytest.raises(InvalidAuthError):
        await validate_openai_compatible_url(
            hass,
            "http://localhost:8004",
            "bad-key",
            capability_path="/audio/speech",
        )

    assert client.post_calls == 0


@pytest.mark.asyncio
async def test_capability_probe_skipped_when_host_unreachable(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreachable host cannot serve the route either — no second attempt."""
    request = httpx.Request("GET", "http://localhost:8004/v1/models")
    client = _FakeClient(
        exc=httpx.ConnectError("refused", request=request), post_status_code=HTTP_OK
    )
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    with pytest.raises(CannotConnectError):
        await validate_openai_compatible_url(
            hass, "http://localhost:8004", capability_path="/audio/speech"
        )

    assert client.post_calls == 0


@pytest.mark.asyncio
async def test_capability_probe_network_error_raises_cannot_connect(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe that cannot complete is a connection failure."""
    request = httpx.Request("POST", "http://localhost:8004/v1/audio/speech")
    client = _FakeClient(
        status_code=HTTP_NOT_FOUND,
        post_exc=httpx.ConnectError("refused", request=request),
    )
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    with pytest.raises(CannotConnectError):
        await validate_openai_compatible_url(
            hass, "http://localhost:8004", capability_path="/audio/speech"
        )


@pytest.mark.asyncio
async def test_no_capability_path_keeps_catalog_failure_final(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Callers without a known route (chat providers) still require the catalog."""
    client = _FakeClient(status_code=HTTP_NOT_FOUND, post_status_code=HTTP_OK)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    with pytest.raises(CannotConnectError):
        await validate_openai_compatible_url(hass, "http://localhost:8004")

    assert client.post_calls == 0


# ---------------------------------------------------------------------------
# catalog-shape tests (issue #653: a single-page app's HTML page answered
# /v1/models with a 200 and passed setup)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_html_200_is_not_a_catalog_and_is_rejected(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 200 serving a web page is not proof of an OpenAI API."""
    client = _FakeClient(status_code=HTTP_OK, body=HTML_BODY)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    with pytest.raises(CannotConnectError):
        await validate_openai_compatible_url(hass, "http://localhost:30202")


@pytest.mark.asyncio
async def test_html_200_falls_through_to_the_capability_probe(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Open WebUI's shape end to end: HTML 200, then 405 on the real route."""
    client = _FakeClient(
        status_code=HTTP_OK,
        body=HTML_BODY,
        post_status_code=HTTP_METHOD_NOT_ALLOWED,
    )
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    with pytest.raises(CannotConnectError):
        await validate_openai_compatible_url(
            hass, "http://localhost:30202", capability_path="/chat/completions"
        )

    # The rejection is now earned by probing the route chat would really use,
    # instead of being a false pass the user only discovers at runtime.
    assert client.post_url == "http://localhost:30202/v1/chat/completions"


@pytest.mark.asyncio
async def test_odd_catalog_shape_is_saved_by_the_capability_probe(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A genuine server with an unusual catalog body is not rejected for it."""
    client = _FakeClient(
        status_code=HTTP_OK,
        body={"models": ["a", "b"]},
        post_status_code=HTTP_BAD_REQUEST,
    )
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    await validate_openai_compatible_url(
        hass, "http://localhost:8000", capability_path="/chat/completions"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"object": "list", "data": [{"id": "m"}]},
        {"data": []},
        [{"id": "m"}],
    ],
)
async def test_real_catalog_shapes_pass_without_a_probe(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch, body: Any
) -> None:
    """The shapes real servers return are accepted on the catalog alone."""
    client = _FakeClient(status_code=HTTP_OK, body=body)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    await validate_openai_compatible_url(
        hass, "http://localhost:8000", capability_path="/chat/completions"
    )

    assert client.post_calls == 0


# ---------------------------------------------------------------------------
# openai_compatible_healthy tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_compatible_healthy_no_url_returns_false(
    hass: HomeAssistant,
) -> None:
    """Missing base_url returns False immediately without any network call."""
    result = await openai_compatible_healthy(hass, None)
    assert result is False


@pytest.mark.asyncio
async def test_openai_compatible_healthy_empty_url_returns_false(
    hass: HomeAssistant,
) -> None:
    """Empty string base_url returns False immediately."""
    result = await openai_compatible_healthy(hass, "")
    assert result is False


@pytest.mark.asyncio
async def test_openai_compatible_healthy_returns_true_on_success(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reachable endpoint returns True."""
    client = _FakeClient(status_code=HTTP_OK)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    result = await openai_compatible_healthy(hass, "http://localhost:8000")
    assert result is True


@pytest.mark.asyncio
async def test_openai_compatible_healthy_returns_false_on_connect_error(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Network error returns False instead of propagating the exception."""
    request = httpx.Request("GET", "http://localhost:8000/v1/models")
    client = _FakeClient(exc=httpx.ConnectError("refused", request=request))
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    result = await openai_compatible_healthy(hass, "http://localhost:8000")
    assert result is False


@pytest.mark.asyncio
async def test_openai_compatible_healthy_returns_false_on_auth_error(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP 401 (InvalidAuthError) returns False instead of propagating."""
    client = _FakeClient(status_code=HTTP_UNAUTHORIZED)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )

    result = await openai_compatible_healthy(hass, "http://localhost:8000", "bad-key")
    assert result is False


# ---------------------------------------------------------------------------
# reasoning_field tests
# ---------------------------------------------------------------------------


def test_reasoning_field_unsupported_model_returns_empty() -> None:
    """Non-thinking models always return {} regardless of enabled flag."""
    assert reasoning_field(model="llama3:8b", enabled=True) == {}
    assert reasoning_field(model="llama3:8b", enabled=False) == {}


def test_reasoning_field_qwen3_enabled_returns_true() -> None:
    """Qwen3-family models return {'reasoning': True} when enabled."""
    result = reasoning_field(model="qwen3:32b", enabled=True)
    assert result == {"reasoning": True}


def test_reasoning_field_qwen3_disabled_returns_false() -> None:
    """Qwen3-family models return {'reasoning': False} when disabled."""
    result = reasoning_field(model="qwen3.5:35b", enabled=False)
    assert result == {"reasoning": False}


def test_reasoning_field_gpt_oss_disabled_returns_false() -> None:
    """gpt-oss models return {'reasoning': False} when disabled."""
    result = reasoning_field(model="gpt-oss", enabled=False)
    assert result == {"reasoning": False}


def test_reasoning_field_qwen3_disabled_returns_false_registry_url() -> None:
    """Registry-prefixed model names are stripped before matching."""
    result = reasoning_field(
        model="registry.ollama.ai/library/qwen3.5:35b", enabled=False
    )
    assert result == {"reasoning": False}


class _TagsResp:
    def __init__(self, payload: Any, status: int = 200) -> None:
        self.status_code = status
        self._payload = payload

    def json(self) -> Any:
        return self._payload


def _tags_client(
    by_url: dict[str, Any], shows: dict[tuple[str, str], Any] | None = None
) -> Any:
    """
    Return a fake HTTP client for /api/tags per server (None: down).

    ``shows`` answers /api/show per (server, model) with a capabilities list;
    a pair it lacks is a 404. Every /api/show asked is recorded on the client.
    """

    class _Client:
        def __init__(self) -> None:
            self.shown: list[tuple[str, str]] = []

        async def get(self, url: str, **_: Any) -> _TagsResp:
            for base, payload in by_url.items():
                if url.startswith(base):
                    if payload is not None:
                        return _TagsResp(payload)
                    break
            msg = f"unreachable: {url}"
            raise httpx.ConnectError(msg)

        async def post(self, url: str, *, json: Any, **_: Any) -> _TagsResp:
            for base in by_url:
                if url.startswith(base):
                    key = (base, json["model"])
                    self.shown.append(key)
                    caps = (shows or {}).get(key)
                    if caps is None:
                        return _TagsResp({"error": "not found"}, status=404)
                    return _TagsResp({"capabilities": caps})
            msg = f"unreachable: {url}"
            raise httpx.ConnectError(msg)

    return _Client()


def _tag(name: str, *caps: str) -> dict[str, Any]:
    return {"name": name, "capabilities": list(caps)}


@pytest.mark.asyncio
async def test_reasoning_field_follows_reported_thinking_capability(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A model whose server reports thinking gets reasoning off by any name (#1141).

    qwen4 is not a name the heuristic knows, so reasoning Off used to send
    nothing and the model thought by default. gemma3 reports no thinking and
    must still get no think field, which some builds reject (#473).
    """
    monkeypatch.setattr(
        utils_mod,
        "get_async_client",
        lambda _hass: _tags_client(
            {
                "http://a:11434": {
                    "models": [
                        _tag("qwen4:latest", "completion", "tools", "thinking"),
                        _tag("gemma3:4b", "completion", "vision"),
                        _tag("qwen3-coder:30b", "completion", "tools"),
                        _tag("gpt-oss:20b", "completion", "thinking"),
                    ]
                }
            }
        ),
    )
    a = "http://a:11434"
    assert reasoning_field(model="qwen4:latest", enabled=False, base_url=a) == {}

    await utils_mod.async_load_ollama_thinking(hass, [a])

    def rf(model: str, *, enabled: Any) -> dict[str, Any]:
        return dict(reasoning_field(model=model, enabled=enabled, base_url=a))

    assert rf("qwen4:latest", enabled=False) == {"reasoning": False}
    # An untagged name is the :latest tag; a URL spelled without the scheme
    # is the same server.
    assert rf("qwen4", enabled=True) == {"reasoning": True}
    assert reasoning_field(model="qwen4:latest", enabled=False, base_url="a:11434") == {
        "reasoning": False
    }
    assert rf("gemma3:4b", enabled=False) == {}
    # The report also overrides a name the heuristic would have matched.
    assert rf("qwen3-coder:30b", enabled=True) == {}
    # gpt-oss keeps its effort value.
    assert rf("gpt-oss:20b", enabled=True) == {"reasoning": "low"}
    # Not listed anywhere: the name heuristic decides, as before.
    assert rf("qwen3:8b", enabled=False) == {"reasoning": False}
    assert rf("llama3:8b", enabled=False) == {}


@pytest.mark.asyncio
async def test_load_ollama_thinking_falls_back_to_name_heuristic(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    No usable report leaves the name heuristic in charge.

    An unreachable server and a build that lists no capabilities teach
    nothing; a new load forgets what an earlier one learned.
    """
    a, b, down = "http://a:11434", "http://b:11434", "http://down:11434"
    by_url: dict[str, Any] = {
        a: {"models": [_tag("qwen4:latest", "completion", "thinking")]},
        b: {"models": [{"name": "qwen4:latest"}, {"name": "mistral:latest"}]},
        down: None,
    }
    monkeypatch.setattr(
        utils_mod, "get_async_client", lambda _hass: _tags_client(by_url)
    )

    await utils_mod.async_load_ollama_thinking(hass, [a, b, down])

    assert reasoning_field(model="qwen4:latest", enabled=False, base_url=a) == {
        "reasoning": False
    }
    # No capabilities listed, or server unreachable: the name decides.
    assert reasoning_field(model="qwen4:latest", enabled=False, base_url=b) == {}
    assert reasoning_field(model="qwen4:latest", enabled=False, base_url=down) == {}
    assert reasoning_field(model="qwen3:8b", enabled=False, base_url=down) == {
        "reasoning": False
    }
    assert reasoning_field(model="mistral:latest", enabled=False, base_url=b) == {}

    await utils_mod.async_load_ollama_thinking(hass, [])

    assert reasoning_field(model="qwen4:latest", enabled=False, base_url=a) == {}


@pytest.mark.asyncio
async def test_reported_thinking_applies_only_to_the_reporting_server(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    One server's report never decides a same-named model on another (#1141 review).

    Server A reports a custom tag as thinking; server B, an older build, lists
    the same name with no capabilities (another model may sit behind it).
    B's copy must go by its name, which sends nothing for an unknown name:
    think true is a 400 there and some builds reject false (#473). Two
    servers that report differently each keep their own answer.
    """
    a, b = "http://a:11434", "http://b:11434"
    by_url: dict[str, Any] = {
        a: {
            "models": [
                _tag("assistant:latest", "completion", "thinking"),
                _tag("qwen3-coder:30b", "completion", "thinking"),
            ]
        },
        b: {
            "models": [
                {"name": "assistant:latest"},
                _tag("qwen3-coder:30b", "completion"),
            ]
        },
    }
    monkeypatch.setattr(
        utils_mod, "get_async_client", lambda _hass: _tags_client(by_url)
    )

    await utils_mod.async_load_ollama_thinking(hass, [a, b])

    assert reasoning_field(model="assistant:latest", enabled=True, base_url=a) == {
        "reasoning": True
    }
    assert reasoning_field(model="assistant:latest", enabled=True, base_url=b) == {}
    assert reasoning_field(model="assistant:latest", enabled=False, base_url=b) == {}
    assert reasoning_field(model="qwen3-coder:30b", enabled=False, base_url=a) == {
        "reasoning": False
    }
    assert reasoning_field(model="qwen3-coder:30b", enabled=True, base_url=b) == {}
    # No server named: the name decides, as before the capability read.
    assert reasoning_field(model="assistant:latest", enabled=True) == {}


@pytest.mark.asyncio
async def test_load_ollama_thinking_asks_show_when_tags_lists_no_capabilities(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A build whose /api/tags lists no capabilities is asked /api/show (#1141 review).

    Ollama documents capabilities on /api/show; only newer builds also list
    them in /api/tags. An empty list says nothing (a proxy may send one), so
    the name decides for that model.
    """
    a = "http://a:11434"
    by_url: dict[str, Any] = {
        a: {
            "models": [
                {"name": "qwen4:latest"},
                {"name": "gemma3:4b"},
                {"name": "custom:latest"},
                _tag("listed:latest", "completion", "thinking"),
                {"name": "qwen3:8b", "capabilities": []},
            ]
        }
    }
    shows = {
        (a, "qwen4:latest"): ["completion", "tools", "thinking"],
        (a, "gemma3:4b"): ["completion", "vision"],
        (a, "qwen3:8b"): [],
    }
    client = _tags_client(by_url, shows)
    monkeypatch.setattr(utils_mod, "get_async_client", lambda _hass: client)

    await utils_mod.async_load_ollama_thinking(hass, [a])

    def rf(model: str, *, enabled: Any) -> dict[str, Any]:
        return dict(reasoning_field(model=model, enabled=enabled, base_url=a))

    assert rf("qwen4:latest", enabled=False) == {"reasoning": False}
    assert rf("gemma3:4b", enabled=True) == {}
    # /api/show failed: the name decides.
    assert rf("custom:latest", enabled=False) == {}
    # Empty lists, from /api/tags or /api/show, say nothing: the name decides.
    assert rf("qwen3:8b", enabled=False) == {"reasoning": False}
    assert rf("listed:latest", enabled=False) == {"reasoning": False}
    # /api/tags already said for listed:latest; only the others were asked.
    assert (a, "listed:latest") not in client.shown
    assert (a, "qwen4:latest") in client.shown


@pytest.mark.asyncio
async def test_load_ollama_thinking_asks_show_a_few_at_a_time(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server listing many models without capabilities is not asked all at once."""
    a = "http://a:11434"
    names = [f"m{i}:latest" for i in range(12)]
    in_flight = 0
    peak = 0

    class _Client:
        async def get(self, _url: str, **_: Any) -> _TagsResp:
            return _TagsResp({"models": [{"name": name} for name in names]})

        async def post(self, _url: str, **_: Any) -> _TagsResp:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            in_flight -= 1
            return _TagsResp({"capabilities": ["completion", "thinking"]})

    monkeypatch.setattr(utils_mod, "get_async_client", lambda _hass: _Client())

    await utils_mod.async_load_ollama_thinking(hass, [a])

    assert peak == utils_mod._OLLAMA_SHOW_CONCURRENCY
    assert all(
        reasoning_field(model=name, enabled=False, base_url=a) == {"reasoning": False}
        for name in names
    )


@pytest.mark.asyncio
async def test_load_ollama_thinking_never_fails_setup(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unexpected client error is "the server did not say", not a setup failure."""

    class _Broken:
        async def get(self, *_: Any, **__: Any) -> Any:
            msg = "DNS resolution disabled"
            raise RuntimeError(msg)

    monkeypatch.setattr(utils_mod, "get_async_client", lambda _hass: _Broken())

    a = "http://a:11434"
    await utils_mod.async_load_ollama_thinking(hass, [a])

    assert reasoning_field(model="qwen4:latest", enabled=False, base_url=a) == {}
    assert reasoning_field(model="qwen3:8b", enabled=False, base_url=a) == {
        "reasoning": False
    }


# ---------------------------------------------------------------------------
# validate_anthropic_key tests
# ---------------------------------------------------------------------------

ANTHROPIC_MODELS_URL = "https://api.anthropic.com/v1/models"


@pytest.mark.asyncio
async def test_validate_anthropic_key_success(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP 200 from Anthropic /v1/models does not raise."""
    client = _FakeClient(status_code=HTTP_OK)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )
    await validate_anthropic_key(hass, "sk-ant-valid")
    assert client.last_url == ANTHROPIC_MODELS_URL
    assert client.last_headers.get("x-api-key") == "sk-ant-valid"
    assert "anthropic-version" in client.last_headers


@pytest.mark.asyncio
async def test_validate_anthropic_key_401_raises_invalid_auth(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP 401 raises InvalidAuthError."""
    client = _FakeClient(status_code=HTTP_UNAUTHORIZED)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )
    with pytest.raises(InvalidAuthError):
        await validate_anthropic_key(hass, "sk-ant-bad")


@pytest.mark.asyncio
async def test_validate_anthropic_key_network_error_raises_cannot_connect(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Network failure raises CannotConnectError."""
    request = httpx.Request("GET", ANTHROPIC_MODELS_URL)
    client = _FakeClient(exc=httpx.ConnectError("refused", request=request))
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )
    with pytest.raises(CannotConnectError):
        await validate_anthropic_key(hass, "sk-ant-any")


@pytest.mark.asyncio
async def test_validate_anthropic_key_server_error_raises_cannot_connect(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP 5xx raises CannotConnectError."""
    client = _FakeClient(status_code=HTTP_SERVER_ERROR)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )
    with pytest.raises(CannotConnectError):
        await validate_anthropic_key(hass, "sk-ant-any")


@pytest.mark.asyncio
async def test_validate_anthropic_key_empty_key_returns_without_error(
    hass: HomeAssistant,
) -> None:
    """Empty api_key returns immediately without making any network call."""
    await validate_anthropic_key(hass, "")


# ---------------------------------------------------------------------------
# anthropic_healthy tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_anthropic_healthy_no_key_returns_false(hass: HomeAssistant) -> None:
    """Missing api_key returns False immediately."""
    assert await anthropic_healthy(hass, None) is False


@pytest.mark.asyncio
async def test_anthropic_healthy_returns_true_on_success(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reachable Anthropic endpoint returns True."""
    client = _FakeClient(status_code=HTTP_OK)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )
    assert await anthropic_healthy(hass, "sk-ant-valid") is True


@pytest.mark.asyncio
async def test_anthropic_healthy_returns_false_on_connect_error(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Network failure returns False instead of propagating."""
    request = httpx.Request("GET", ANTHROPIC_MODELS_URL)
    client = _FakeClient(exc=httpx.ConnectError("refused", request=request))
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )
    assert await anthropic_healthy(hass, "sk-ant-any") is False


@pytest.mark.asyncio
async def test_anthropic_healthy_returns_false_on_auth_error(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP 401 returns False instead of propagating."""
    client = _FakeClient(status_code=HTTP_UNAUTHORIZED)
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )
    assert await anthropic_healthy(hass, "sk-ant-bad") is False


# ---------------------------------------------------------------------------
# thinking_configurable tests (issue #580)
# ---------------------------------------------------------------------------


def test_thinking_none_sends_nothing_for_all_providers() -> None:
    """Provider default (None) never sends thinking fields."""
    for provider in ("openai", "openai_compatible", "gemini", "anthropic", "ollama"):
        assert (
            thinking_configurable(provider_type=provider, reasoning=None, budget=512)
            == {}
        )


def test_thinking_unknown_effort_string_sends_nothing_for_cloud_openai() -> None:
    """Cloud OpenAI only forwards known effort levels."""
    assert thinking_configurable(provider_type="openai", reasoning="frobnicate") == {}


def test_thinking_openai_compatible_forwards_custom_effort() -> None:
    """llama.cpp-style servers own the effort vocabulary - pass verbatim."""
    assert thinking_configurable(
        provider_type="openai_compatible", reasoning="xhigh"
    ) == {"reasoning_effort": "xhigh"}
    assert thinking_configurable(
        provider_type="openai_compatible", reasoning="none"
    ) == {"reasoning_effort": "none"}


def test_thinking_ollama_returns_empty() -> None:
    """Ollama thinking flows through reasoning_field, not this helper."""
    assert thinking_configurable(provider_type="ollama", reasoning=True) == {}


def test_thinking_openai_effort_only() -> None:
    """Cloud OpenAI forwards effort levels and ignores On/Off."""
    assert thinking_configurable(provider_type="openai", reasoning="medium") == {
        "reasoning_effort": "medium"
    }
    assert thinking_configurable(provider_type="openai", reasoning=True) == {}
    assert thinking_configurable(provider_type="openai", reasoning=False) == {}


def test_thinking_openai_compatible_off() -> None:
    """Off sends reasoning_effort=none and enable_thinking=False (llama.cpp)."""
    config = thinking_configurable(
        provider_type="openai_compatible", reasoning=False, budget=512
    )
    assert config == {
        "reasoning_effort": "none",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }


def test_thinking_openai_compatible_on_with_budget() -> None:
    """On sends enable_thinking=True plus the per-request budget."""
    config = thinking_configurable(
        provider_type="openai_compatible", reasoning=True, budget=512
    )
    assert config == {
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": True},
            "thinking_budget_tokens": 512,
        }
    }


def test_thinking_openai_compatible_effort() -> None:
    """Effort levels map to reasoning_effort for llama.cpp-style servers."""
    config = thinking_configurable(provider_type="openai_compatible", reasoning="low")
    assert config == {"reasoning_effort": "low"}


def test_thinking_gemini_always_uses_budget_never_level() -> None:
    """
    Gemini sends only thinking_budget on the pinned stack.

    google-ai-generativelanguage 0.10.0's ThinkingConfig protobuf has no
    thinking_level field; setting it crashes langchain-google-genai 3.1.0 at
    proto marshaling ("Unknown field for ThinkingConfig: thinking_level"),
    Gemini 3-family models included. Field-hit during #580 integration
    testing.
    """
    for model in ("gemini-2.5-flash", "gemini-3.5-flash-lite"):
        assert thinking_configurable(
            provider_type="gemini", reasoning=False, model=model
        ) == {"thinking_budget": 0}
        assert thinking_configurable(
            provider_type="gemini", reasoning=True, budget=512, model=model
        ) == {"thinking_budget": 512}
        assert thinking_configurable(
            provider_type="gemini", reasoning=True, model=model
        ) == {"thinking_budget": -1}
        # Effort strings have no budget-API equivalent; known ones mean On.
        assert thinking_configurable(
            provider_type="gemini", reasoning="low", model=model
        ) == {"thinking_budget": -1}
        assert (
            thinking_configurable(
                provider_type="gemini", reasoning="frobnicate", model=model
            )
            == {}
        )
        for config in (
            thinking_configurable(
                provider_type="gemini", reasoning=value, budget=512, model=model
            )
            for value in (False, True, "low", "high")
        ):
            assert "thinking_level" not in config


def test_thinking_anthropic_enforces_api_constraints() -> None:
    """Anthropic: budget floor 1024, max_tokens above budget, temperature 1."""
    config = thinking_configurable(
        provider_type="anthropic", reasoning=True, budget=512
    )
    assert config["thinking"] == {
        "type": "enabled",
        "budget_tokens": ANTHROPIC_THINKING_MIN_BUDGET,
    }
    assert (
        config["max_tokens"]
        == ANTHROPIC_THINKING_MIN_BUDGET + ANTHROPIC_THINKING_RESPONSE_TOKENS
    )
    assert config["temperature"] == 1
    big = thinking_configurable(provider_type="anthropic", reasoning=True, budget=8192)
    assert big["thinking"] == {"type": "enabled", "budget_tokens": 8192}
    assert thinking_configurable(provider_type="anthropic", reasoning=False) == {}


def test_thinking_anthropic_caps_budget_below_output_limit() -> None:
    """A UI-permitted oversized budget is clamped so max_tokens stays valid."""
    config = thinking_configurable(
        provider_type="anthropic", reasoning=True, budget=131072
    )
    assert config["thinking"] == {
        "type": "enabled",
        "budget_tokens": ANTHROPIC_THINKING_MAX_BUDGET,
    }
    assert (
        config["max_tokens"]
        == ANTHROPIC_THINKING_MAX_BUDGET + ANTHROPIC_THINKING_RESPONSE_TOKENS
    )


def test_thinking_anthropic_ignores_stale_effort_strings() -> None:
    """An effort left over from another provider type must not enable thinking."""
    assert thinking_configurable(provider_type="anthropic", reasoning="medium") == {}


def test_reasoning_field_passes_effort_through_for_gpt_oss() -> None:
    """gpt-oss models get the configured effort verbatim, not the heuristic."""
    assert reasoning_field(model="gpt-oss:20b", enabled="high") == {"reasoning": "high"}
    assert reasoning_field(model="gpt-oss:20b", enabled=True) == {"reasoning": "low"}
    # Boolean-style models treat any truthy value as on.
    assert reasoning_field(model="qwen3:8b", enabled="high") == {"reasoning": True}
    assert reasoning_field(model="qwen3:8b", enabled=False) == {"reasoning": False}


def test_thinking_gemini_output_marshals_to_protobuf() -> None:
    """
    Everything _thinking_gemini emits must survive proto marshaling.

    Guards the field-hit #580 crash: a pydantic field that exists on
    ChatGoogleGenerativeAI but not on the installed ThinkingConfig protobuf
    (thinking_level on google-ai-generativelanguage 0.10.0) only explodes in
    _prepare_params, so this exercises the real marshaling path.
    """
    for reasoning, budget in ((True, 512), (True, None), (False, None)):
        config = thinking_configurable(
            provider_type="gemini",
            reasoning=reasoning,
            budget=budget,
            model="gemini-3.5-flash-lite",
        )
        model = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=SecretStr("test-key"),
            **config,
        )
        params = model._prepare_params(stop=None)
        assert params.thinking_config is not None


# ---------------------------------------------------------------------------
# gemini_sampling_configurable tests (Gemini 3 default-temperature TODO)
# ---------------------------------------------------------------------------


def test_is_gemini_3_or_later_matches_family() -> None:
    """Gemini 3-family names match; earlier and non-Gemini names do not."""
    assert is_gemini_3_or_later("gemini-3.5-flash-lite")
    assert is_gemini_3_or_later("gemini-3.7-flash")
    assert is_gemini_3_or_later("models/gemini-3.1-flash-lite")
    assert not is_gemini_3_or_later("gemini-2.5-flash-lite")
    assert not is_gemini_3_or_later("gpt-5")
    assert not is_gemini_3_or_later(None)
    assert not is_gemini_3_or_later("")


def test_gemini_sampling_gemini3_default_temp_rebinds_to_recommended() -> None:
    """A still-default 0.2 on a Gemini 3 model becomes 1.0 with top_p unset."""
    assert gemini_sampling_configurable(
        model="gemini-3.5-flash-lite",
        temperature=0.2,
        top_p=1.0,
        recommended_temperature=0.2,
    ) == {"temperature": GEMINI_3_RECOMMENDED_TEMPERATURE, "top_p": None}


def test_gemini_sampling_pre_gemini3_keeps_configured_values() -> None:
    """Gemini 2.5 keeps the configured temperature and top_p unchanged."""
    assert gemini_sampling_configurable(
        model="gemini-2.5-flash-lite",
        temperature=0.2,
        top_p=1.0,
        recommended_temperature=0.2,
    ) == {"temperature": 0.2, "top_p": 1.0}


def test_gemini_sampling_gemini3_custom_temp_is_honored_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A user-set non-default temperature is kept, with a warning logged."""
    with caplog.at_level("WARNING"):
        config = gemini_sampling_configurable(
            model="gemini-3.5-flash-lite",
            temperature=0.7,
            top_p=1.0,
            recommended_temperature=0.2,
        )
    assert config == {"temperature": 0.7, "top_p": 1.0}
    assert any("Gemini 3" in record.message for record in caplog.records)


def test_gemini_sampling_gemini3_explicit_recommended_temp_no_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An explicit 1.0 is passed through without any warning."""
    with caplog.at_level("WARNING"):
        config = gemini_sampling_configurable(
            model="gemini-3.8-flash",
            temperature=1.0,
            top_p=1.0,
            recommended_temperature=0.2,
        )
    assert config == {"temperature": 1.0, "top_p": 1.0}
    assert not caplog.records


@pytest.mark.parametrize(
    ("saved", "served"),
    [
        ("gemini-2.5-pro", "gemini-3.8-flash"),
        ("gemini-2.5-flash", "gemini-3.5-flash-lite"),
        ("models/gemini-2.5-flash", "gemini-3.5-flash-lite"),
        ("gemini-3.7-flash", "gemini-3.8-flash"),
        ("gemini-3.5-flash", "gemini-3.6-flash"),
    ],
)
def test_gemini_auto_routed_name_gets_gemini3_sampling_and_one_warning(
    saved: str,
    served: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A deprecated ID Google answers with a Gemini 3 model is sampled as one.

    Since 2026-12-01 gemini-2.5-pro/flash requests are served by Gemini 3
    models; the old name check kept them at 0.2, which Google warns against.
    The route is logged once per name, not on every model build.
    """
    monkeypatch.setattr(utils_mod, "_warned_gemini_routes", set())
    assert gemini_served_model(saved) == served
    assert is_gemini_3_or_later(saved)
    with caplog.at_level("WARNING"):
        for _ in range(2):
            assert gemini_sampling_configurable(
                model=saved,
                temperature=0.2,
                top_p=1.0,
                recommended_temperature=0.2,
            ) == {"temperature": GEMINI_3_RECOMMENDED_TEMPERATURE, "top_p": None}
    route_logs = [r for r in caplog.records if "deprecated" in r.getMessage()]
    assert len(route_logs) == 1
    assert served in route_logs[0].getMessage()


def test_gemini_listed_models_are_not_auto_routed() -> None:
    """No offered Gemini model is one Google answers with another model."""
    for spec in MODEL_CATEGORY_SPECS.values():
        for model in spec.get("providers", {}).get("gemini", []):
            assert model not in GEMINI_AUTO_ROUTED_MODELS, model
            assert gemini_served_model(model) == model


def test_gemini_sampling_none_inputs_pass_through() -> None:
    """Missing temperature or recommended default never triggers the rebind."""
    assert gemini_sampling_configurable(
        model="gemini-3.5-flash-lite",
        temperature=None,
        top_p=None,
        recommended_temperature=0.2,
    ) == {"temperature": None, "top_p": None}
    assert gemini_sampling_configurable(
        model="gemini-3.5-flash-lite",
        temperature=0.2,
        top_p=1.0,
        recommended_temperature=None,
    ) == {"temperature": 0.2, "top_p": 1.0}


def test_gemini_sampling_output_survives_model_reconstruction() -> None:
    """
    The rebound values must survive the configurable-fields path for real.

    RunnableConfigurableFields reconstructs ChatGoogleGenerativeAI via
    __init__ with every configurable entry passed explicitly (temperature
    is a non-Optional float there, so None would raise), and
    _prepare_params drops None values from the request. Exercise both with
    the real class: temperature lands at 1.0 and top_p is absent from the
    generated GenerationConfig.
    """
    config = gemini_sampling_configurable(
        model="gemini-3.5-flash-lite",
        temperature=0.2,
        top_p=1.0,
        recommended_temperature=0.2,
    )
    model = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=SecretStr("test-key"),
        **config,
    )
    params = model._prepare_params(stop=None)
    assert params.temperature == GEMINI_3_RECOMMENDED_TEMPERATURE
    assert "top_p" not in params


# ---------------------------------------------------------------------------
# Ollama URL normalization (issue #749)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        (" ollama:11434/ ", "http://ollama:11434"),
        ("http://ollama:11434//", "http://ollama:11434"),
        ("https://ollama.example", "https://ollama.example"),
        ("http://host/ollama/", "http://host/ollama"),
    ],
)
def test_normalized_ollama_url(value: Any, expected: str | None) -> None:
    """One server has one spelling: scheme added, slashes and padding dropped."""
    assert normalized_ollama_url(value) == expected


def test_configured_ollama_urls_counts_one_server_once() -> None:
    """The same server spelled two ways in the options is checked once."""
    options = {
        CONF_OLLAMA_URL: "ollama:11434",
        CONF_OLLAMA_CHAT_URL: "http://ollama:11434/",
    }

    assert configured_ollama_urls(options) == ["http://ollama:11434"]


def test_redact_url_survives_a_malformed_url() -> None:
    """A malformed URL is logged as invalid instead of raising."""
    assert redact_url("http://[broken:11434") == "<invalid URL>"
    assert redact_url("http://ollama:notaport") == "<invalid URL>"


@pytest.mark.asyncio
async def test_ollama_healthy_is_false_for_a_malformed_url(
    hass: HomeAssistant,
) -> None:
    """A malformed saved URL fails its check instead of aborting setup."""
    with pytest.raises(CannotConnectError):
        await validate_ollama_url(hass, "http://[broken:11434")
    assert await ollama_healthy(hass, "http://[broken:11434") is False


@pytest.mark.asyncio
async def test_validate_ollama_url_maps_an_invalid_url_to_cannot_connect(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An httpx.InvalidURL from the client is a failed check, not a crash."""

    class _RejectingClient:
        async def get(self, *_args: Any, **_kwargs: Any) -> Any:
            msg = "Invalid port"
            raise httpx.InvalidURL(msg)

    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: _RejectingClient(),
    )

    with pytest.raises(CannotConnectError):
        await validate_ollama_url(hass, "http://ollama:11434")


@pytest.mark.parametrize(
    "statuses",
    [
        (HTTP_SERVER_ERROR, None, 401),  # catalog failed, route unauthorized
        (HTTP_SERVER_ERROR, None, 404),  # catalog failed, route not served
        (HTTP_OK, {"not": "a catalog"}, HTTP_OK),  # not a catalog, route served
    ],
)
async def test_probe_logs_never_show_a_base_urls_login(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    statuses: tuple[int, Any, int],
) -> None:
    """A base URL may carry user:password; the debug lines drop it (#1006)."""
    get_status, body, post_status = statuses
    client = _FakeClient(
        status_code=get_status, body=body, post_status_code=post_status
    )
    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils.get_async_client",
        lambda _hass: client,
    )
    caplog.set_level(logging.DEBUG)

    with contextlib.suppress(CannotConnectError, InvalidAuthError):
        await validate_openai_compatible_url(
            hass, "http://user:s3cret@face-api:8000/v1", capability_path="/audio/speech"
        )

    assert "OpenAI-compatible" in caplog.text
    assert "s3cret" not in caplog.text
    assert "face-api:8000" in caplog.text


@pytest.mark.asyncio
async def test_default_ollama_model_keeps_the_former_default_a_server_has(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    An update must not run a default nobody pulled (#1107).

    Only a server known to hold just the earlier default keeps it; one with
    the new default, with neither, or that did not answer gets the new one.
    """
    old, both, neither, down = (f"http://{n}:11434" for n in ("a", "b", "c", "d"))
    monkeypatch.setattr(
        utils_mod,
        "get_async_client",
        lambda _hass: _tags_client(
            {
                old: {
                    "models": [
                        _tag("gpt-oss:latest", "completion", "thinking"),
                        _tag("qwen3-vl:8b", "completion", "vision"),
                        # Listed without capabilities: still installed.
                        {"name": "qwen3:8b"},
                        _tag("qwen3:4b", "completion"),
                    ]
                },
                both: {
                    "models": [
                        _tag("gpt-oss:latest", "completion"),
                        _tag("qwen3.8:latest", "completion"),
                    ]
                },
                neither: {"models": [_tag("llama3:8b", "completion")]},
                down: None,
            }
        ),
    )
    await utils_mod.async_load_ollama_thinking(hass, [old, both, neither, down])

    default = utils_mod.default_ollama_model
    assert default("chat", old) == "gpt-oss"
    assert default("chat", "a:11434") == "gpt-oss"
    assert default("vlm", old) == "qwen3-vl:8b"
    assert default("summarization", old) == "qwen3:8b"
    assert default("sentinel", old) == "qwen3:4b"
    assert default("embedding", old) == "mxbai-embed-large"
    for url in (both, neither, down):
        assert default("chat", url) == "qwen3.8"
    assert default("vlm", neither) == "qwen3.5:9b"

    # The next setup replaces what a server listed only if it answers again.
    monkeypatch.setattr(
        utils_mod,
        "get_async_client",
        lambda _hass: _tags_client({old: None, both: {"models": []}}),
    )
    await utils_mod.async_load_ollama_thinking(hass, [old, both])
    assert default("chat", old) == "gpt-oss"
    assert utils_mod._OLLAMA_INSTALLED[both] == frozenset()
