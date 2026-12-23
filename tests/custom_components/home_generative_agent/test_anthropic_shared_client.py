# ruff: noqa: S101
"""
Issue #618: the Anthropic SDK client is built once, off the event loop.

``configurable_fields`` rebuilds ``ChatAnthropic`` through ``__init__`` on
every call, which discards the lazily cached SDK client; the SDK constructor
reads ``~/.config/anthropic/active_config`` (anthropic >= 0.98), so each turn
blocked the loop on file I/O. These tests pin the per-call rebuild that the
workaround exists for, and the sharing that neutralises it.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import logging
import threading
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_core.runnables import ConfigurableField
from pydantic import SecretStr

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

from custom_components.home_generative_agent.const import (
    ANTHROPIC_DEFAULT_MAX_TOKENS,
    ANTHROPIC_THINKING_MAX_BUDGET,
    ANTHROPIC_THINKING_RESPONSE_TOKENS,
)
from custom_components.home_generative_agent.core import anthropic_client
from custom_components.home_generative_agent.core import utils as utils_module
from custom_components.home_generative_agent.core.anthropic_client import (
    LOGGER,
    SAMPLING_PARAMS_REJECTED_BY_SDK_2,
    SharedClientChatAnthropic,
    async_prime_async_client,
)
from custom_components.home_generative_agent.core.utils import thinking_configurable

_CONFIG = {"configurable": {"model": "claude-sonnet-4-6", "temperature": 0.7}}
_INSTANCES: list[_FakeSdkClient] = []


class _FakeSdkClient:
    """Stands in for ``anthropic.AsyncClient``; records the constructing thread."""

    def __init__(self, **params: Any) -> None:
        self.params = params
        self.thread = threading.current_thread().name
        self.platform_headers_thread: str | None = None
        _INSTANCES.append(self)

    def platform_headers(self) -> dict[str, str]:
        self.platform_headers_thread = threading.current_thread().name
        return {}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # ChatAnthropic reads the base URL from the environment; a developer box
    # pointing at a proxy must not change what these tests assert.
    for var in ("ANTHROPIC_API_URL", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    _INSTANCES.clear()
    yield
    _INSTANCES.clear()


@pytest.fixture
def sdk_ctor() -> Iterator[Any]:
    with patch("anthropic.AsyncClient", side_effect=_FakeSdkClient) as ctor:
        yield ctor


def _model(cls: type[ChatAnthropic] = SharedClientChatAnthropic, **kwargs: Any) -> Any:
    kwargs.setdefault("anthropic_api_key", SecretStr("sk-test"))
    kwargs.setdefault("model", "claude-sonnet-4-6")
    return cls(streaming=True, **kwargs)  # type: ignore[call-arg]


def _provider(cls: type[ChatAnthropic] = SharedClientChatAnthropic, **kw: Any) -> Any:
    return _model(cls, **kw).configurable_fields(
        model=ConfigurableField(id="model"),
        temperature=ConfigurableField(id="temperature"),
        thinking=ConfigurableField(id="thinking"),
        max_tokens=ConfigurableField(id="max_tokens"),
    )


def _prime_in_thread(model: Any) -> None:
    thread = threading.Thread(target=lambda: model._async_client, name="executor")
    thread.start()
    thread.join()


def _per_call_copy(provider: Any) -> Any:
    """Return the concrete model a single ``ainvoke`` would run against."""
    bound = provider.with_config(config=_CONFIG)
    prepared, _ = bound._prepare(bound.config)
    return prepared


def test_plain_chat_anthropic_rebuilds_the_sdk_client_every_call(sdk_ctor: Any) -> None:
    """
    Pin the upstream behaviour the workaround exists for: one client per call.

    If this starts failing, langchain-core carries the cached client across
    ``_prepare`` and ``SharedClientChatAnthropic`` may no longer be needed.
    """
    provider = _provider(ChatAnthropic)
    _prime_in_thread(provider.default)
    assert sdk_ctor.call_count == 1

    for _ in range(3):
        copy = _per_call_copy(provider)
        assert copy is not provider.default
        _ = copy._async_client
    assert sdk_ctor.call_count == 4
    assert [c.thread for c in _INSTANCES] == ["executor"] + ["MainThread"] * 3


def test_shared_client_is_built_once_and_reused_by_every_copy(
    sdk_ctor: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER.name)
    provider = _provider()
    _prime_in_thread(provider.default)
    assert sdk_ctor.call_count == 1
    primed = provider.default._async_client
    assert primed.thread == "executor"

    for _ in range(3):
        copy = _per_call_copy(provider)
        assert isinstance(copy, SharedClientChatAnthropic)
        assert copy is not provider.default
        assert "_async_client" not in copy.__dict__
        assert copy._async_client is primed

    assert sdk_ctor.call_count == 1
    assert "on the event loop" not in caplog.text
    assert caplog.text.count("Built the Anthropic SDK client") == 1


def test_bind_tools_and_model_copy_keep_the_shared_client(sdk_ctor: Any) -> None:
    """Every LangChain path that derives a model from the primed one shares it."""
    provider = _provider()
    _prime_in_thread(provider.default)
    primed = provider.default._async_client

    bound = provider.with_config(config=_CONFIG).bind_tools(
        [{"name": "t", "description": "d", "input_schema": {"type": "object"}}]
    )
    assert bound.bound._async_client is primed
    assert provider.default.model_copy(update={"temperature": 0.1})._async_client is (
        primed
    )
    assert sdk_ctor.call_count == 1


def test_equal_params_share_across_independent_models(sdk_ctor: Any) -> None:
    """Sharing is by value of the client parameters, not by object identity."""
    primed = _model(default_headers={"X-A": "1", "X-B": "2"})
    _prime_in_thread(primed)
    same = _model(
        default_headers={"X-B": "2", "X-A": "1"},
        shared_async_client=primed.shared_async_client,
        shared_client_params=primed.shared_client_params,
    )
    assert same._async_client is primed._async_client
    assert sdk_ctor.call_count == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"anthropic_api_key": SecretStr("sk-other")},
        {"anthropic_api_url": "https://proxy.local"},
        {"anthropic_proxy": "http://proxy:3128"},
        {"max_retries": 9},
        {"default_request_timeout": 30.0},
        {"default_headers": {"X-A": "1"}},
    ],
)
async def test_copy_with_different_client_params_builds_its_own_client(
    sdk_ctor: Any, caplog: pytest.LogCaptureFixture, kwargs: dict[str, Any]
) -> None:
    """A copy must never reuse a client built for another endpoint or key."""
    caplog.set_level(logging.DEBUG, logger=LOGGER.name)
    primed = _model()
    _prime_in_thread(primed)
    other = _model(
        shared_async_client=primed.shared_async_client,
        shared_client_params=primed.shared_client_params,
        **kwargs,
    )

    own = other._async_client

    assert own is not primed._async_client
    assert sdk_ctor.call_count == 2
    assert other.shared_async_client is own
    assert "on the event loop" in caplog.text


def test_shared_client_passes_the_base_class_parameters(sdk_ctor: Any) -> None:
    """Sharing changes where the client is built, not how."""
    assert sdk_ctor.call_count == 0
    provider = _provider()
    client = _per_call_copy(provider)._async_client
    assert client.params["api_key"] == "sk-test"
    assert client.params["base_url"] == "https://api.anthropic.com"
    assert "http_client" in client.params
    assert client.params["default_headers"]["User-Agent"]


@pytest.mark.usefixtures("sdk_ctor")
def test_serialization_omits_the_client() -> None:
    provider = _provider()
    _prime_in_thread(provider.default)
    dumped = provider.default.to_json()
    assert "shared_async_client" not in dumped.get("kwargs", {})
    assert "shared_client_params" not in dumped.get("kwargs", {})
    assert "shared_async_client" not in repr(provider.default)


def test_attribute_error_inside_construction_is_not_masked_by_pydantic() -> None:
    """Pydantic turns a swallowed AttributeError into 'no attribute _async_client'."""
    model = _model()

    def _renamed(_self: Any) -> Any:
        msg = "renamed"
        raise AttributeError(msg)

    with (
        patch.object(ChatAnthropic, "_client_params", property(_renamed)),
        pytest.raises(RuntimeError, match="renamed"),
    ):
        _ = model._async_client


async def test_async_prime_builds_the_client_in_the_executor(sdk_ctor: Any) -> None:
    executor_threads: list[str] = []

    class _Hass:
        async def async_add_executor_job(
            self, func: Callable[..., Any], *args: Any
        ) -> Any:
            def _run() -> Any:
                executor_threads.append(threading.current_thread().name)
                return func(*args)

            return await asyncio.get_running_loop().run_in_executor(None, _run)

    provider = _provider()
    await async_prime_async_client(_Hass(), provider.default)  # type: ignore[arg-type]

    assert sdk_ctor.call_count == 1
    primed = provider.default._async_client
    assert primed.thread == executor_threads[0] != "MainThread"
    # The SDK's platform headers read /etc/os-release on first use; the prime
    # takes that read off the loop as well.
    assert primed.platform_headers_thread == executor_threads[0]

    copy = _per_call_copy(provider)
    assert copy._async_client is primed
    assert sdk_ctor.call_count == 1


@pytest.mark.skipif(
    importlib.util.find_spec("anthropic.lib.credentials") is None,
    reason="anthropic < 0.98 has no credential discovery; nothing to observe",
)
async def test_real_sdk_reads_the_credential_file_once_off_the_loop() -> None:
    """
    Issue #618 against the real SDK: no mocks around the client constructor.

    Counts every read of ``~/.config/anthropic/active_config`` while priming
    and then serving five per-request copies, and asserts at most one read
    total, never on the event loop. This is the only test that fails on the
    SDK behaviour itself; the others patch ``anthropic.AsyncClient`` and cannot.
    """
    from anthropic.lib.credentials import _constants as credentials  # noqa: PLC0415

    reads: list[str] = []
    real_read = credentials._read_active_config_pointer

    def _counting_read() -> str | None:
        reads.append(threading.current_thread().name)
        return real_read()

    class _Hass:
        async def async_add_executor_job(
            self, func: Callable[..., Any], *args: Any
        ) -> Any:
            return await asyncio.get_running_loop().run_in_executor(None, func, *args)

    provider = _provider()
    with patch.object(credentials, "_read_active_config_pointer", _counting_read):
        await async_prime_async_client(_Hass(), provider.default)  # type: ignore[arg-type]
        primed = provider.default._async_client
        for _ in range(5):
            copy = _per_call_copy(provider)
            assert copy._async_client is primed
            copy._async_client.platform_headers()

    # The 0.x SDK reads the file once when the client is built; 2.x with an
    # explicit API key never reads it (#878). Either way, never on the loop.
    assert len(reads) <= 1
    assert threading.current_thread().name not in reads
    assert "MainThread" not in reads


# --- Issue #929: anthropic>=2 sends API version 2026-10-21 -------------------


def _payload(model: Any, **kwargs: Any) -> dict[str, Any]:
    return model._get_request_payload([HumanMessage(content="hi")], **kwargs)


def _sent_sampling(payload: dict[str, Any], name: str) -> Any:
    """Return a sampling param wherever langchain-anthropic put it, or None."""
    if name in payload:
        return payload[name]
    return (payload.get("extra_body") or {}).get(name)


@pytest.fixture
def sdk_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(anthropic_client, "sdk_rejects_sampling_params", lambda: True)


@pytest.fixture
def sdk_1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(anthropic_client, "sdk_rejects_sampling_params", lambda: False)


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("0.125.0", False),
        ("1.17.0", False),
        ("2.0.0", True),
        ("2.3.0", True),
        ("v2.3.0", True),
        ("", False),
    ],
)
def test_sdk_major_version_decides_whether_sampling_is_rejected(
    monkeypatch: pytest.MonkeyPatch, version: str, *, expected: bool
) -> None:
    import anthropic  # noqa: PLC0415

    monkeypatch.setattr(anthropic, "__version__", version)
    anthropic_client.sdk_rejects_sampling_params.cache_clear()
    try:
        assert anthropic_client.sdk_rejects_sampling_params() is expected
    finally:
        anthropic_client.sdk_rejects_sampling_params.cache_clear()


@pytest.mark.usefixtures("sdk_2")
def test_sdk_2_sends_no_sampling_params() -> None:
    """``temperature: Extra inputs are not permitted`` (#929)."""
    provider = _provider()
    copy = _per_call_copy(provider)
    assert copy.temperature is None

    payload = _payload(copy)
    for name in SAMPLING_PARAMS_REJECTED_BY_SDK_2:
        assert _sent_sampling(payload, name) is None

    direct = _model(temperature=0.2, top_p=0.9, top_k=5)
    assert (direct.temperature, direct.top_p, direct.top_k) == (None, None, None)
    payload = _payload(direct, temperature=0.3, top_p=0.8, top_k=3)
    for name in SAMPLING_PARAMS_REJECTED_BY_SDK_2:
        assert _sent_sampling(payload, name) is None
    assert "extra_body" not in payload


@pytest.mark.usefixtures("sdk_2")
def test_sdk_2_keeps_unrelated_extra_body() -> None:
    payload = _payload(_model(), extra_body={"temperature": 0.5, "metadata_x": 1})
    assert payload["extra_body"] == {"metadata_x": 1}


@pytest.mark.usefixtures("sdk_1")
def test_older_sdks_keep_sending_temperature() -> None:
    copy = _per_call_copy(_provider())
    assert copy.temperature == _CONFIG["configurable"]["temperature"]
    assert _sent_sampling(_payload(copy), "temperature") == 0.7


@pytest.mark.parametrize("model", ["claude-haiku-4-5-20251001", "claude-sonnet-4-6"])
def test_max_tokens_default_is_sized_for_the_requested_model(model: str) -> None:
    """``max_tokens: 128000 > 64000 ... claude-haiku-4-5-20251001`` (#929)."""
    provider = _provider()
    assert provider.default.max_tokens is None
    bound = provider.with_config(config={"configurable": {"model": model}})
    copy, _ = bound._prepare(bound.config)
    assert copy.max_tokens is None
    assert _payload(copy)["max_tokens"] == ANTHROPIC_DEFAULT_MAX_TOKENS


def _profile_raises(_model: str) -> dict[str, Any]:
    msg = "unhashable"
    raise TypeError(msg)


@pytest.mark.parametrize(
    ("profile", "expected"),
    [
        (lambda _model: {"max_output_tokens": 8192}, 8192),
        (lambda _model: {"max_output_tokens": 0}, ANTHROPIC_DEFAULT_MAX_TOKENS),
        (lambda _model: {"max_output_tokens": None}, ANTHROPIC_DEFAULT_MAX_TOKENS),
        (_profile_raises, ANTHROPIC_DEFAULT_MAX_TOKENS),
    ],
    ids=["limit", "zero", "none", "type-error"],
)
def test_max_tokens_default_is_capped_at_the_model_limit(
    monkeypatch: pytest.MonkeyPatch,
    profile: Callable[[str], dict[str, Any]],
    expected: int,
) -> None:
    import langchain_anthropic.chat_models as lc_chat_models  # noqa: PLC0415

    monkeypatch.setattr(lc_chat_models, "_get_default_model_profile", profile)
    assert _payload(_model(model="claude-small"))["max_tokens"] == expected


def test_max_tokens_default_for_an_unknown_model() -> None:
    model = _model(model="claude-not-in-any-profile")
    assert _payload(model)["max_tokens"] == ANTHROPIC_DEFAULT_MAX_TOKENS


def test_explicit_max_tokens_is_kept() -> None:
    model = _model(max_tokens=2048)
    assert _payload(model)["max_tokens"] == 2048


@pytest.mark.parametrize("rejects", [True, False])
def test_extended_thinking_keeps_its_max_tokens(
    monkeypatch: pytest.MonkeyPatch, *, rejects: bool
) -> None:
    monkeypatch.setattr(
        anthropic_client, "sdk_rejects_sampling_params", lambda: rejects
    )
    thinking = thinking_configurable(
        provider_type="anthropic", reasoning=True, budget=ANTHROPIC_THINKING_MAX_BUDGET
    )
    bound = _provider().with_config(
        config={"configurable": {"model": "claude-haiku-4-5-20251001", **thinking}}
    )
    copy, _ = bound._prepare(bound.config)
    payload = _payload(copy)
    assert payload["max_tokens"] == (
        ANTHROPIC_THINKING_MAX_BUDGET + ANTHROPIC_THINKING_RESPONSE_TOKENS
    )
    assert payload["thinking"]["budget_tokens"] == ANTHROPIC_THINKING_MAX_BUDGET
    assert _sent_sampling(payload, "temperature") == (None if rejects else 1)


async def test_wire_request_matches_the_installed_sdk() -> None:
    """
    The real SDK, no patching of the SDK-version gate: what goes on the wire.

    Pins the assumption the gate rests on: SDK major 2 sends API version
    ``2026-10-21``, so no sampling parameter may reach the body.
    """
    import anthropic  # noqa: PLC0415

    # anthropic 2.x is built on httpx2, older SDKs on httpx.
    httpx: Any = importlib.import_module(
        "httpx2" if importlib.util.find_spec("httpx2") else "httpx"
    )
    requests: list[Any] = []

    def _handler(request: Any) -> Any:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    bound = _provider().with_config(
        config={"configurable": {"model": "claude-haiku-4-5", "temperature": 0.7}}
    )
    copy, _ = bound._prepare(bound.config)
    copy.streaming = False
    transport = httpx.MockTransport(_handler)
    async with anthropic.DefaultAsyncHttpxClient(transport=transport) as http:
        copy.shared_async_client = anthropic.AsyncClient(
            api_key="sk-test", http_client=http
        )
        copy.shared_client_params = copy._shared_client_params()
        await copy.ainvoke([HumanMessage(content="hi")])

    assert len(requests) == 1
    body = json.loads(requests[0].content)
    assert body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_TOKENS
    if anthropic_client.sdk_rejects_sampling_params():
        assert requests[0].headers["anthropic-version"] == "2026-10-21"
        for name in SAMPLING_PARAMS_REJECTED_BY_SDK_2:
            assert name not in body
    else:
        assert requests[0].headers["anthropic-version"] != "2026-10-21"
        assert body["temperature"] == 0.7


# --- #932: Opus 4.7 and later take adaptive thinking, no sampling params ----


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-4-7", True),
        ("claude-opus-4-8", True),
        ("claude-opus-4-7-20260101", True),
        ("claude-opus-5", True),
        ("claude-opus-5-5", True),
        ("claude-sonnet-5", True),
        ("claude-sonnet-5-5", True),
        ("claude-fable-5-1", True),
        ("claude-opus-4-10", True),
        ("claude-opus-4-6", False),
        ("claude-opus-4-1", False),
        ("claude-opus-4-20250514", False),
        ("claude-opus-4-1-20250805", False),
        ("claude-sonnet-4-20250514", False),
        ("claude-sonnet-4-6", False),
        ("claude-sonnet-4-5", False),
        ("claude-haiku-4-5-20251001", False),
        ("claude-3-7-sonnet-latest", False),
        ("", False),
        (None, False),
    ],
)
def test_model_is_adaptive_only(model: object, *, expected: bool) -> None:
    assert anthropic_client.model_is_adaptive_only(model) is expected


@pytest.mark.parametrize(
    ("budget", "effort"),
    [(None, "high"), (1024, "low"), (2048, "low"), (4096, "medium"), (32768, "high")],
)
def test_thinking_on_opus_4_7_is_adaptive_with_an_effort(
    budget: int | None, effort: str
) -> None:
    thinking = thinking_configurable(
        provider_type="anthropic",
        reasoning=True,
        budget=budget,
        model="claude-opus-4-7",
    )
    assert thinking["thinking"] == {"type": "adaptive"}
    assert thinking["reasoning_effort"] == effort
    assert "temperature" not in thinking


@pytest.mark.parametrize(
    ("budget", "max_tokens"),
    [
        (1024, ANTHROPIC_DEFAULT_MAX_TOKENS),
        (32768, 32768 + ANTHROPIC_THINKING_RESPONSE_TOKENS),
    ],
)
def test_adaptive_thinking_keeps_the_room_the_budget_gave(
    budget: int, max_tokens: int
) -> None:
    """Adaptive thinking still needs output room; a large budget keeps it."""
    thinking = thinking_configurable(
        provider_type="anthropic",
        reasoning=True,
        budget=budget,
        model="claude-opus-4-7",
    )
    assert thinking["max_tokens"] == max_tokens


@pytest.mark.usefixtures("sdk_1")
@pytest.mark.parametrize("model", ["claude-fable-5", "claude-sonnet-5-5"])
def test_langchains_own_checks_never_see_a_rejected_temperature(model: str) -> None:
    """langchain-anthropic raises on temperature for these models; drop it first."""
    bound = _adaptive_provider().with_config(
        config={"configurable": {"model": model, "temperature": 0.2}}
    )
    copy, _ = bound._prepare(bound.config)
    assert _sent_sampling(_payload(copy), "temperature") is None


def test_thinking_off_on_opus_4_7_sends_nothing() -> None:
    """Adaptive thinking is off by default on Opus 4.7: no field is needed."""
    assert (
        thinking_configurable(
            provider_type="anthropic", reasoning=False, model="claude-opus-4-7"
        )
        == {}
    )


# --- #1109: Claude 5 thinks unless told not to; few models can be told -------


@pytest.mark.parametrize(
    ("model", "thinks", "can_stop"),
    [
        ("claude-haiku-5-5", True, True),
        ("claude-opus-5", True, True),
        ("claude-sonnet-5", True, True),
        ("claude-sonnet-5-5", True, False),
        ("claude-sonnet-5-6", True, False),
        ("claude-opus-5-5", True, False),
        ("claude-opus-5-6", True, False),
        ("claude-fable-5-2", True, False),
        ("claude-mythos-5-2", True, False),
        ("claude-haiku-6", True, False),
        ("claude-opus-4-7", False, True),
        ("claude-opus-4-8", False, True),
        ("claude-sonnet-4-6", False, True),
        ("claude-haiku-4-5-20251001", False, True),
        ("", False, True),
        (None, False, True),
    ],
)
def test_which_claude_models_think_and_which_can_stop(
    model: object, *, thinks: bool, can_stop: bool
) -> None:
    assert anthropic_client.model_thinks_by_default(model) is thinks
    assert anthropic_client.model_can_turn_thinking_off(model) is can_stop


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-haiku-5-5", {"thinking": {"type": "disabled"}}),
        ("claude-sonnet-5-6", {"reasoning_effort": "low"}),
        ("claude-opus-5-6", {"reasoning_effort": "low"}),
        ("claude-fable-5-2", {"reasoning_effort": "low"}),
        ("claude-haiku-4-5-20251001", {}),
        ("claude-opus-4-7", {}),
    ],
)
def test_thinking_off_configurable(model: str, expected: dict[str, Any]) -> None:
    assert anthropic_client.thinking_off_configurable(model) == expected


def test_thinking_off_on_haiku_5_5_sends_disabled() -> None:
    assert thinking_configurable(
        provider_type="anthropic", reasoning=False, model="claude-haiku-5-5"
    ) == {"thinking": {"type": "disabled"}}


def test_thinking_off_on_a_model_that_always_thinks_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Off cannot be honored on Sonnet 5.6: lowest effort, and say so once."""
    model = "claude-sonnet-5-6"
    utils_module._warned_anthropic_always_thinks.discard(model)
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            assert thinking_configurable(
                provider_type="anthropic", reasoning=False, model=model
            ) == {"reasoning_effort": "low"}
    warnings = [r for r in caplog.records if "always thinks" in r.getMessage()]
    assert len(warnings) == 1
    assert model in warnings[0].getMessage()


def test_thinking_default_on_claude_5_sends_nothing() -> None:
    """No setting keeps the model's own default (adaptive on Claude 5)."""
    assert (
        thinking_configurable(
            provider_type="anthropic", reasoning=None, model="claude-haiku-5-5"
        )
        == {}
    )


@pytest.mark.parametrize("model", ["claude-sonnet-5-6", "claude-haiku-5-5"])
def test_thinking_on_claude_5_is_adaptive(model: str) -> None:
    thinking = thinking_configurable(
        provider_type="anthropic", reasoning=True, budget=4096, model=model
    )
    assert thinking["thinking"] == {"type": "adaptive"}
    assert thinking["reasoning_effort"] == "medium"


def test_haiku_5_5_with_thinking_off_reaches_the_payload() -> None:
    bound = _adaptive_provider().with_config(
        config={
            "configurable": {
                "model": "claude-haiku-5-5",
                "temperature": 0.2,
                **anthropic_client.thinking_off_configurable("claude-haiku-5-5"),
            }
        }
    )
    copy, _ = bound._prepare(bound.config)
    payload = _payload(copy)
    assert payload["thinking"] == {"type": "disabled"}
    assert _sent_sampling(payload, "temperature") is None


def test_sonnet_5_6_with_thinking_off_sends_the_lowest_effort() -> None:
    """The API refuses `disabled` here and says to set effort low instead."""
    bound = _adaptive_provider().with_config(
        config={
            "configurable": {
                "model": "claude-sonnet-5-6",
                "temperature": 0.2,
                **anthropic_client.thinking_off_configurable("claude-sonnet-5-6"),
            }
        }
    )
    copy, _ = bound._prepare(bound.config)
    payload = _payload(copy)
    assert payload["output_config"]["effort"] == "low"
    assert (payload.get("thinking") or {}).get("type") != "disabled"


def test_thinking_on_older_models_keeps_its_budget() -> None:
    thinking = thinking_configurable(
        provider_type="anthropic",
        reasoning=True,
        budget=4096,
        model="claude-sonnet-4-6",
    )
    assert thinking["thinking"] == {"type": "enabled", "budget_tokens": 4096}


def _adaptive_provider() -> Any:
    return _model().configurable_fields(
        model=ConfigurableField(id="model"),
        temperature=ConfigurableField(id="temperature"),
        thinking=ConfigurableField(id="thinking"),
        max_tokens=ConfigurableField(id="max_tokens"),
        reasoning_effort=ConfigurableField(id="reasoning_effort"),
    )


@pytest.mark.usefixtures("sdk_1")
def test_opus_4_7_gets_no_sampling_params_even_on_an_old_sdk() -> None:
    """Rejected on any API version, so the 1.x SDK's requests omit them too."""
    bound = _adaptive_provider().with_config(
        config={"configurable": {"model": "claude-opus-4-7", "temperature": 0.2}}
    )
    copy, _ = bound._prepare(bound.config)
    payload = _payload(copy)
    for name in ("temperature", "top_p", "top_k"):
        assert _sent_sampling(payload, name) is None


@pytest.mark.usefixtures("sdk_1")
def test_older_models_keep_their_temperature_on_an_old_sdk() -> None:
    bound = _adaptive_provider().with_config(
        config={"configurable": {"model": "claude-sonnet-4-6", "temperature": 0.2}}
    )
    copy, _ = bound._prepare(bound.config)
    assert _sent_sampling(_payload(copy), "temperature") == 0.2


@pytest.mark.parametrize("rejects", [True, False])
def test_opus_4_7_thinking_request_is_adaptive_with_effort(
    monkeypatch: pytest.MonkeyPatch, *, rejects: bool
) -> None:
    """The request the API gets: adaptive thinking, an effort, no budget."""
    monkeypatch.setattr(
        anthropic_client, "sdk_rejects_sampling_params", lambda: rejects
    )
    thinking = thinking_configurable(
        provider_type="anthropic", reasoning=True, budget=4096, model="claude-opus-4-7"
    )
    bound = _adaptive_provider().with_config(
        config={
            "configurable": {"model": "claude-opus-4-7", "temperature": 0.2, **thinking}
        }
    )
    copy, _ = bound._prepare(bound.config)
    payload = _payload(copy)
    assert payload["thinking"] == {"type": "adaptive"}
    assert "budget_tokens" not in payload["thinking"]
    effort = (payload.get("output_config") or {}).get("effort") or (
        payload.get("extra_body", {}).get("output_config", {}).get("effort")
    )
    assert effort == "medium"
    assert _sent_sampling(payload, "temperature") is None
    assert payload["max_tokens"] == thinking["max_tokens"]
