"""Fallback wrappers for LLM/VLM/embedding model chains."""

from __future__ import annotations

import asyncio
import importlib
import logging
import math
import re
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic
from typing import TYPE_CHECKING, Any, cast

import aiohttp
from homeassistant.exceptions import HomeAssistantError
from langchain_core.messages import HumanMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from ..const import EMBEDDING_MODEL_DIMS  # noqa: TID252
from .prompt_cache import adapt_system_message_for_model
from .provider_stall import (
    budget_is_split,
    counts_as_stall_evidence,
    member_timeout,
)

if TYPE_CHECKING:
    from collections.abc import (
        AsyncIterator,
        Awaitable,
        Callable,
        Collection,
        Generator,
        Iterable,
        Sequence,
    )

    from langchain_core.language_models import LanguageModelInput
    from langchain_core.messages import BaseMessage

    from .provider_stall import ProviderStallTracker

LOGGER = logging.getLogger(__name__)

# How long an embedding fallback whose build could not be checked is skipped
# before its build is read again (#857).
_VERIFY_RETRY_S = 60.0
# How often a chain whose every member's circuit breaker is open still tries
# one of them (#881). Quoted in docs/configuration.md.
HALF_OPEN_PROBE_INTERVAL_S = 10.0

FALLBACK_RETRYABLE_EXCEPTIONS: tuple[type[Exception], ...] = (
    TimeoutError,
    ConnectionError,
    OSError,
    HomeAssistantError,
)

try:
    from langchain_core.exceptions import LangChainException

    FALLBACK_RETRYABLE_EXCEPTIONS += (LangChainException,)
except ImportError:
    pass

# The provider SDKs are moving from httpx to httpx2 (openai 3, anthropic 2;
# langchain-ollama and the health checks stay on httpx), and neither
# package's exceptions subclass the other's, so match both (#878).
_HTTP_TRANSPORT_ERRORS: tuple[type[Exception], ...] = ()
_HTTP_TIMEOUTS: tuple[type[Exception], ...] = ()
_HTTP_POOL_TIMEOUTS: tuple[type[Exception], ...] = ()
# aiohttp's ConnectionTimeoutError is left out: it also covers a wait for a
# free slot in our own connection pool.
_CONNECT_ERRORS: tuple[type[Exception], ...] = (aiohttp.ClientConnectorError,)
for _http_module in ("httpx", "httpx2"):
    try:
        _http = importlib.import_module(_http_module)
    except ImportError:
        continue
    _HTTP_TRANSPORT_ERRORS += (_http.TransportError,)
    _HTTP_TIMEOUTS += (_http.TimeoutException,)
    _HTTP_POOL_TIMEOUTS += (_http.PoolTimeout,)
    _CONNECT_ERRORS += (_http.ConnectError, _http.ConnectTimeout)
FALLBACK_RETRYABLE_EXCEPTIONS += _HTTP_TRANSPORT_ERRORS

try:
    from openai import BadRequestError as OpenAIBadRequestError
except ImportError:
    OpenAIBadRequestError = None  # type: ignore[assignment, misc]

# Sampling parameters that can be safely omitted when a model rejects them
# (e.g. OpenAI reasoning-style models only accept the default temperature=1,
# and non-reasoning models reject reasoning_effort outright). Each name must
# match a registered ConfigurableField id so the retry can null it.
DROPPABLE_SAMPLING_PARAMS = frozenset({"temperature", "top_p", "reasoning_effort"})

_UNSUPPORTED_PARAM_CODES = frozenset({"unsupported_value", "unsupported_parameter"})
# The Responses API names a rejected parameter by its request path; map each
# to the configurable field the retry nulls (reasoning_effort is sent as
# reasoning.effort there).
_RESPONSES_PARAM_FIELDS = {"reasoning.effort": "reasoning_effort"}
# langchain-openai raises a Responses stream's error event as
# ValueError("<code>: <message>") and its response.failed event as
# ValueError(str(ResponseError)), "ResponseError(code='<code>', ...)", without the SDK's
# typed status errors. Only a message that starts with a transient code counts:
# a refusal or 400 whose text merely quotes one must not move to another
# provider.
_RESPONSES_STREAM_TRANSIENT = re.compile(
    r"(?:ResponseError\(code=')?(?:rate_limit_exceeded|server_error)\b"
)


def unsupported_sampling_param(err: Exception) -> str | None:
    """Return the droppable sampling param an OpenAI 400 rejected, if any."""
    if OpenAIBadRequestError is None or not isinstance(err, OpenAIBadRequestError):
        return None
    param = getattr(err, "param", None)
    if isinstance(param, str):
        param = _RESPONSES_PARAM_FIELDS.get(param, param)
    code = getattr(err, "code", None)
    if param in DROPPABLE_SAMPLING_PARAMS and code in _UNSUPPORTED_PARAM_CODES:
        return param
    return None


def _config_dropping(config: Any, dropped: dict[str, Any]) -> Any:
    """Merge dropped sampling params into a Runnable config."""
    if not dropped:
        return config
    return _merge_config(config, {"configurable": dropped})


def unsupported_sampling_param_in_chain(
    err: BaseException, max_depth: int = 10
) -> str | None:
    """Return the droppable param rejected anywhere in an exception cause chain."""
    current: BaseException | None = err
    for _ in range(max_depth):
        if current is None:
            return None
        if isinstance(current, Exception) and (
            param := unsupported_sampling_param(current)
        ):
            return param
        current = current.__cause__
    return None


def _record_dropped_param(err: Exception, dropped: dict[str, Any]) -> None:
    """Register the rejected param for the retry, re-raising if not droppable."""
    param = unsupported_sampling_param(err)
    if param is None or param in dropped:
        raise err
    dropped[param] = None
    LOGGER.warning(
        "Model rejected unsupported parameter %r (%s); retrying without it. "
        "Configure the model's %s to its supported default to avoid this retry.",
        param,
        _safe_err_summary(err),
        param,
    )


async def ainvoke_dropping_unsupported_params(
    model: Any,
    input_data: Any,
    config: Any = None,
    **kwargs: Any,
) -> Any:
    """
    Invoke a model, dropping sampling params its provider rejects with a 400.

    Some OpenAI models (o-series / gpt-5-style reasoning models and certain
    mini deployments) only accept the default temperature/top_p and reject any
    other value with ``unsupported_value``. Configurable-field models omit a
    param entirely when it is None, so retry with the rejected param nulled.

    NOTE: the config-merge retry only works on configurable-field models. It
    is a no-op on tool-bound models (bind_tools bakes params into a concrete
    binding) — the chat path handles those by rebinding in agent/graph.py.
    """
    if isinstance(model, (FallbackChatModel, FallbackVLM)):
        # The wrapper already drops rejected params per provider; merging
        # drops into the shared config here would silently null sampling
        # params for every provider in the chain.
        return await model.ainvoke(input_data, config, **kwargs)
    dropped: dict[str, Any] = {}
    while True:
        # Omit a None config entirely: duck-typed models (e.g. Sentinel test
        # doubles) may only accept ainvoke(messages).
        call_config = _config_dropping(config, dropped)
        try:
            if call_config is None:
                return await model.ainvoke(input_data, **kwargs)
            return await model.ainvoke(input_data, call_config, **kwargs)
        except Exception as err:  # noqa: BLE001 — re-raised unless droppable
            _record_dropped_param(err, dropped)


def invoke_dropping_unsupported_params(
    model: Any,
    input_data: Any,
    config: Any = None,
    **kwargs: Any,
) -> Any:
    """Sync variant of ainvoke_dropping_unsupported_params for executor calls."""
    dropped: dict[str, Any] = {}
    while True:
        call_config = _config_dropping(config, dropped)
        try:
            if call_config is None:
                return model.invoke(input_data, **kwargs)
            return model.invoke(input_data, call_config, **kwargs)
        except Exception as err:  # noqa: BLE001 — re-raised unless droppable
            _record_dropped_param(err, dropped)


_HTTP_NOT_FOUND = 404
# How far down __cause__ to look: provider wrappers re-raise the SDK's error
# once or twice with ``raise ... from`` (langchain-google-genai wraps Gemini's).
_MAX_CAUSE_DEPTH = 5


def is_model_not_found(err: BaseException) -> bool:
    """
    Return True if the provider answered 404: it does not have this model.

    Ollama says 'model "x" not found, try pulling it first'; OpenAI,
    Anthropic and Gemini return their own 404s for an unknown model name, and
    an OpenAI-compatible server at the wrong path does the same. Each SDK
    carries the status differently (``status_code``, or ``code`` for Google),
    and some wrappers keep the SDK error only as the cause, so the causes are
    walked. ``__context__`` is not: an error raised while some caller was
    handling a 404 (a rejected key, say) is not a missing model.
    """
    seen: BaseException | None = err
    for _ in range(_MAX_CAUSE_DEPTH):
        if seen is None:
            return False
        for attr in ("status_code", "code"):
            value = getattr(seen, attr, None)
            # HTTPStatus and plain ints compare equal to 404; grpc and str
            # codes do not.
            if isinstance(value, int) and value == _HTTP_NOT_FOUND:
                return True
        seen = seen.__cause__
    return False


def _log_provider_failure(
    kind: str, provider_id: str, position: int, total: int, err: Exception
) -> None:
    """
    Log a provider the chain is moving past.

    A missing model is a configuration problem rather than an outage, so it
    is logged at ERROR and says so: the chain still moves on (#752, #759), and
    this line is how a typo or an unpulled model on the primary stays visible
    while a fallback covers for it.
    """
    if is_model_not_found(err):
        LOGGER.error(
            "%s failed for provider %s (provider %d/%d): the provider "
            "does not have the configured model; pull it or fix the model "
            "name. Trying the next provider. %s",
            kind,
            provider_id,
            position,
            total,
            _safe_err_summary(err),
        )
        return
    LOGGER.warning(
        "%s failed for provider %s (provider %d/%d): %s",
        kind,
        provider_id,
        position,
        total,
        _safe_err_summary(err),
    )


# SDK timeout errors that do not subclass TimeoutError: openai/anthropic
# APITimeoutError (an APIConnectionError) and google-api-core's
# DeadlineExceeded.
_TIMEOUT_ERROR_NAMES = frozenset({"APITimeoutError", "DeadlineExceeded"})


def is_timeout_error(err: BaseException) -> bool:
    """Return True if the provider took too long to answer (#828)."""
    seen: BaseException | None = err
    for _ in range(_MAX_CAUSE_DEPTH):
        if seen is None:
            return False
        if isinstance(seen, TimeoutError) or type(seen).__name__ in (
            _TIMEOUT_ERROR_NAMES
        ):
            return True
        if isinstance(seen, _HTTP_TIMEOUTS):
            return True
        seen = seen.__cause__
    return False


# openai/anthropic wrap a refused or dropped connection in their own
# APIConnectionError ("Connection error."), which subclasses neither
# ConnectionError nor the httpx errors; the transport error is its cause.
_CONNECTION_ERROR_NAMES = frozenset({"APIConnectionError"})
# h11 rejects a malformed header value with the value in its message
# ("Illegal header value b'Bearer <key>\\n'"), and httpcore, httpx and httpx2
# raise their own LocalProtocolError with the same text. An API key with a
# stray space or newline therefore sits in that error's message.
_HEADER_ECHO_ERROR_NAMES = frozenset({"LocalProtocolError"})


def is_empty_content_error(err: BaseException) -> bool:
    """Return True if the model answered, but ran out of length with no text."""
    seen: BaseException | None = err
    for _ in range(_MAX_CAUSE_DEPTH):
        if seen is None:
            return False
        if isinstance(seen, EmptyModelContentError):
            return True
        seen = seen.__cause__
    return False


def _next_in_chain(err: BaseException) -> BaseException | None:
    """Return the error a traceback prints after this one, if any."""
    if err.__cause__ is not None:
        return err.__cause__
    return None if err.__suppress_context__ else err.__context__


# Links walked before a chain is assumed to hide a header echo. Real chains
# are 1-4 deep (SDK -> httpx -> httpcore -> h11); past this, fail closed.
_MAX_HEADER_ECHO_DEPTH = 32


def echoes_request_headers(err: BaseException | None) -> bool:
    """
    Return True if this error or one a traceback prints after it may hold a header.

    Follows ``__context__`` too, unlike the classifiers above, because a
    traceback prints it. A chain too long to walk counts as an echo, so a
    deep wrapper cannot hide one.
    """
    seen: set[int] = set()
    current = err
    while current is not None and id(current) not in seen:
        if len(seen) >= _MAX_HEADER_ECHO_DEPTH:
            return True
        if type(current).__name__ in _HEADER_ECHO_ERROR_NAMES:
            return True
        seen.add(id(current))
        current = _next_in_chain(current)
    return False


def _raise_if_header_echo(err: Exception, kind: str) -> None:
    """
    Raise a type-only stand-in for an error that may hold a header value.

    For a failure the chain does not retry, which is re-raised to the caller:
    its message or causes would otherwise reach a traceback, and graph.py
    copies its text into the chat reply and the conversation checkpoint.
    """
    if echoes_request_headers(err):
        msg = f"{kind} failed: {_safe_err_summary(err)}"
        raise HomeAssistantError(msg) from None


def is_connection_error(err: BaseException) -> bool:
    """
    Return True if the call failed in transport, not in the provider's answer (#880).

    A refused or dropped connection, and also any transport timeout or pool
    wait: callers that need to tell those apart check `is_timeout_error` first.
    """
    seen: BaseException | None = err
    for _ in range(_MAX_CAUSE_DEPTH):
        if seen is None:
            return False
        if isinstance(seen, (ConnectionError, *_HTTP_TRANSPORT_ERRORS)):
            return True
        if type(seen).__name__ in _CONNECTION_ERROR_NAMES:
            return True
        seen = seen.__cause__
    return False


def never_connected(err: BaseException) -> bool:
    """
    Return True if no connection to the provider was made at all.

    A refused connection, an address nothing answers at, or a server that
    takes the attempt and never completes it (a sleeping Mac, #1026). The
    Ollama client raises a plain ``ConnectionError`` for the first two, and
    the Gemini client connects through aiohttp. A connection that was made
    and then dropped or went quiet does not count.
    """
    seen: BaseException | None = err
    for _ in range(_MAX_CAUSE_DEPTH):
        if seen is None:
            return False
        if isinstance(seen, (ConnectionRefusedError, *_CONNECT_ERRORS)):
            return True
        if type(seen) is ConnectionError:
            return True
        seen = seen.__cause__
    return False


class _TurnScope:
    """The providers one conversation turn could not connect to."""

    def __init__(self) -> None:
        self.unreachable: set[str] = set()
        # When each provider last answered, on the loop's clock: a try that
        # began before that and fails after it says nothing new.
        self.answered_at: dict[str, float] = {}
        # A task the turn started keeps this object after the turn has ended
        # (a camera worker started from a state change a tool caused), so the
        # turn's end closes it: what the turn learned stops applying.
        self.closed = False


# A turn that uses a tool calls the model at least twice, and each call waited
# out the connect timeout on a sleeping server before its fallback answered
# (#1027). The scope lives for one turn and changes only the order that turn's
# calls try a chain in, unlike the stall tracker and the circuit breakers, so
# it cannot hold a provider out of another feature. Tasks the turn starts
# share it.
_turn_scope: ContextVar[_TurnScope | None] = ContextVar("hga_turn_scope", default=None)


@contextmanager
def skipping_unreachable_providers() -> Generator[None]:
    """Try last, in the calls made inside, a provider one of them could not reach."""
    scope = _TurnScope()
    token = _turn_scope.set(scope)
    try:
        yield
    finally:
        scope.closed = True
        scope.unreachable.clear()
        _turn_scope.reset(token)


def _open_turn() -> _TurnScope | None:
    """Return the turn's scope while the turn is running, else None."""
    scope = _turn_scope.get()
    return None if scope is None or scope.closed else scope


def _unreachable_last(
    wrapper: FallbackChatModel | FallbackVLM, members: list[int], probes: list[str]
) -> tuple[list[int], int]:
    """
    Move the members an earlier call could not connect to last.

    Those an earlier call of this turn could not reach, and those the
    entry's tracker holds unreachable after failed attempts in a row.

    They are still tried when every other member fails, so a fallback that
    cannot answer costs nothing new. Nothing is counted against a member for
    being moved, and a call made of half-open tries keeps its order, which
    the breaker chose (#881).

    Also returns how many members share the caller's time. Those moved for
    the turn do not: the member ahead of them gets all that is left, as it
    did when it was tried after them, and they get what it leaves. With a
    member the tracker holds, every member keeps its share.
    """
    if probes:
        return members, len(members)
    scope = _open_turn()
    tracker = wrapper.stall_tracker
    ids = [wrapper.chain[i][2] for i in members]
    in_turn = {p for p in ids if scope is not None and p in scope.unreachable}
    others = [p for p in ids if p not in in_turn]
    held: set[str] = set()
    # Across turns and features (#1027): the entry's tracker counted failed
    # connection attempts in a row, whichever chain made them. It is asked
    # only when a member could go ahead, as its answer can use up the one
    # try in place that a wait allows.
    if tracker is not None and len(others) > 1:
        held = {p for p in others if not tracker.take_place_in_chain(p)}
    unreachable = in_turn | held
    first = [i for i in members if wrapper.chain[i][2] not in unreachable]
    last = [i for i in members if wrapper.chain[i][2] in unreachable]
    if not first or not last:
        return members, len(members)
    # A member moved for this turn gets what the one ahead leaves. One the
    # tracker holds may be back already, as another feature's failures put
    # it there, so it keeps its share of the time: a fallback that hangs
    # ahead of it must not use up the call.
    sharing = len(members) if held else len(first)
    LOGGER.debug(
        "Not reached earlier, so tried last: %s",
        ", ".join(wrapper.chain[i][2] for i in last),
    )
    return first + last, sharing


def _is_retryable(err: Exception) -> bool:
    """Return True if the exception should trigger a fallback attempt."""
    if isinstance(err, FALLBACK_RETRYABLE_EXCEPTIONS):
        return True
    if is_timeout_error(err) or is_connection_error(err):
        return True
    if is_model_not_found(err):
        # The next provider may have the model; a missing one at any position
        # moves the chain on and is recorded, so the circuit breaker can skip
        # it (#752, #759). _log_provider_failure keeps it loud.
        return True
    if unsupported_sampling_param(err) is not None:
        # A sampling-param 400 that survived the in-provider drop retry:
        # treat the provider as misconfigured — record the failure (so the
        # circuit breaker can open) and let the chain try the next provider.
        return True
    if isinstance(err, ValueError) and _RESPONSES_STREAM_TRANSIENT.match(str(err)):
        return True
    # Also retry on rate-limit / API errors from common providers
    err_str = str(err).lower()
    return any(
        keyword in err_str
        for keyword in (
            "rate limit",
            "ratelimit",
            "too many requests",
            "timeout",
            "internal server error",
            "bad gateway",
            "service unavailable",
        )
    )


def _safe_err_summary(err: Exception | None) -> str:
    """Return a truncated, safe error string for logging."""
    if err is None:
        return "No provider was available"
    summary = f"{type(err).__name__}: {str(err)[:200]}"
    if echoes_request_headers(err) and type(err).__name__ not in (
        _CONNECTION_ERROR_NAMES
    ):
        # Its message, or one it was built from, may hold the API key; the
        # SDKs' "Connection error." is the only text known to be safe.
        summary = type(err).__name__
    elif type(err).__name__ not in _CONNECTION_ERROR_NAMES:
        return summary
    # The SDKs say only "Connection error." for anything raised while sending
    # (a refused connection, a TLS failure, a bad header), so name the cause.
    # Its type only: h11 puts a rejected header's value, the API key, in its
    # message, and this text reaches the chat reply.
    cause: BaseException = err
    for _ in range(_MAX_CAUSE_DEPTH):
        if cause.__cause__ is None:
            break
        cause = cause.__cause__
    if cause is err:
        return summary
    return f"{summary} (cause: {type(cause).__name__})"


def _merge_config(
    base: dict[str, Any] | None, override: dict[str, Any] | None
) -> dict[str, Any]:
    """Merge Runnable config dicts while preserving existing configurable values."""
    merged = dict(base or {})
    if not override:
        return merged

    for key, value in override.items():
        if key == "configurable" and isinstance(value, dict):
            existing = merged.get("configurable")
            merged["configurable"] = {
                **(existing if isinstance(existing, dict) else {}),
                **value,
            }
        else:
            merged[key] = value
    return merged


def _merge_model_config(model: Any, config: dict[str, Any] | None) -> dict[str, Any]:
    """Merge new config with any config already bound to a model."""
    existing = getattr(model, "config", None)
    return _merge_config(existing if isinstance(existing, dict) else None, config)


class EmptyModelContentError(HomeAssistantError):
    """The model used up its output length without answering anything."""


def _retryable_empty_response(result: Any) -> HomeAssistantError | None:
    """Return retryable error when a model hit length limit with empty content."""
    content = getattr(result, "content", None)
    if content:
        return None
    if getattr(result, "tool_calls", None):
        return None

    metadata_raw: Any = getattr(result, "response_metadata", {}) or {}
    if not isinstance(metadata_raw, dict):
        return None
    metadata = cast("dict[str, Any]", metadata_raw)
    finish_reason = metadata.get("finish_reason") or metadata.get("done_reason")
    incomplete = metadata.get("incomplete_details")
    # The Responses API reports an exhausted output budget as an incomplete
    # status, not a finish reason.
    out_of_tokens = (
        metadata.get("status") == "incomplete"
        and isinstance(incomplete, dict)
        and incomplete.get("reason") == "max_output_tokens"
    )
    if str(finish_reason).lower() not in {"length", "max_tokens"} and not out_of_tokens:
        return None

    model_name = metadata.get("model_name") or metadata.get("model")
    msg = f"Empty model content after length-limited response from {model_name}"
    return EmptyModelContentError(msg)


def _raise_for_retryable_empty_response(result: Any) -> None:
    """Raise when a result should be retried through fallback."""
    if retry_err := _retryable_empty_response(result):
        raise retry_err


class CircuitBreaker:
    """
    Simple in-memory circuit breaker for model providers.

    A breaker only helps by skipping to another provider. A chain whose
    every member is held out would refuse every call for the whole cooldown,
    even with a provider already back (#881), so it still tries them, each
    at most once every `probe_interval_seconds` and one try at a time
    (`due_for_probe`, `begin_probe`, `end_probe`).
    """

    def __init__(
        self,
        threshold: int = 3,
        window_seconds: float = 60.0,
        cooldown_seconds: float = 120.0,
        probe_interval_seconds: float = HALF_OPEN_PROBE_INTERVAL_S,
    ) -> None:
        """Initialize circuit breaker with thresholds."""
        self.threshold = threshold
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self.probe_interval_seconds = probe_interval_seconds
        self._failures: dict[str, list[float]] = {}
        self._disabled_until: dict[str, float] = {}
        self._last_probe: dict[str, float] = {}
        self._probing: set[str] = set()

    def record_failure(self, provider_id: str) -> None:
        """Record a failure for the given provider."""
        now = monotonic()
        self._failures.setdefault(provider_id, []).append(now)
        self._failures[provider_id] = [
            t for t in self._failures[provider_id] if now - t <= self.window_seconds
        ]
        if len(self._failures[provider_id]) >= self.threshold:
            already_open = now < self._disabled_until.get(provider_id, 0.0)
            self._disabled_until[provider_id] = now + self.cooldown_seconds
            if not already_open:
                # It just failed: its first half-open try waits an interval.
                self._last_probe[provider_id] = now
                LOGGER.warning(
                    "Circuit breaker opened for provider %s (disabled for %.0fs)",
                    provider_id,
                    self.cooldown_seconds,
                )

    def record_success(self, provider_id: str) -> None:
        """Clear failures for a provider that succeeded."""
        self._failures.pop(provider_id, None)
        if provider_id in self._disabled_until:
            del self._disabled_until[provider_id]

    def is_available(self, provider_id: str) -> bool:
        """Return True if the provider is not currently circuit-broken."""
        until = self._disabled_until.get(provider_id, 0.0)
        return monotonic() >= until

    def due_for_probe(
        self, provider_ids: Sequence[str], *, in_turn: bool = False
    ) -> list[str]:
        """
        Return those of `provider_ids` whose half-open try is due (#881).

        `provider_ids` are a chain's members held out only by their breakers,
        in the order the chain tries them, when no other member can be called.
        A member is due once `probe_interval_seconds` have passed since its
        breaker opened or its last try ended, unless a try of it is running;
        none due means a real outage still fails fast between tries. A member
        not yet due holds back those after it, so the chain is tried from the
        primary down and a fallback is not used alone while the primary may
        be back; one being tried does not, so a slow try of the primary does
        not hold back the rest, unless `in_turn` (a chain whose answering
        member becomes the one it uses from then on).
        """
        now = monotonic()
        due: list[str] = []
        for p in provider_ids:
            if p in self._probing:
                if in_turn:
                    break
                continue
            if now - self._last_probe.get(p, -math.inf) < self.probe_interval_seconds:
                break
            due.append(p)
        return due

    def begin_probe(self, provider_id: str) -> bool:
        """
        Reserve a due member for a half-open try; False if no longer due.

        Reserved only as its own try starts, so a slow try of the primary
        does not hold the others back. The caller ends it with `end_probe`
        however the try ends; an answer closes the breaker, and a failure
        leaves its cooldown as it was.
        """
        if not self.due_for_probe([provider_id]):
            return False
        self._probing.add(provider_id)
        self._last_probe[provider_id] = monotonic()
        LOGGER.debug(
            "Every provider's circuit breaker is open; trying %s anyway.",
            provider_id,
        )
        return True

    def end_probe(self, provider_id: str) -> None:
        """Release a member `begin_probe` reserved; its next try waits an interval."""
        self._probing.discard(provider_id)
        self._last_probe[provider_id] = monotonic()

    def next_probe_in(
        self, provider_ids: Sequence[str], *, in_turn: bool = False
    ) -> float | None:
        """
        Return the seconds until one of them can be tried again.

        As in `due_for_probe`, the first member not being tried decides it;
        None while every one is being tried, or with `in_turn` while the
        first one is.
        """
        now = monotonic()
        for p in provider_ids:
            if p in self._probing:
                if in_turn:
                    return None
                continue
            until = min(
                self._disabled_until.get(p, 0.0),
                self._last_probe.get(p, -math.inf) + self.probe_interval_seconds,
            )
            return max(0.0, until - now)
        return None


def _retry_hint(
    circuit_breaker: CircuitBreaker,
    provider_ids: Sequence[str],
    *,
    in_turn: bool = False,
) -> str:
    """Say when one of `provider_ids`, all held out by the breaker, is tried."""
    wait = circuit_breaker.next_probe_in(provider_ids, in_turn=in_turn)
    if wait is None:
        return "one is being tried now"
    return f"one is tried again in {max(1, math.ceil(wait))} s"


def _held_open(circuit_breaker: CircuitBreaker | None, provider_id: str) -> bool:
    """Return True if the breaker still holds `provider_id` out of a call."""
    return circuit_breaker is not None and not circuit_breaker.is_available(provider_id)


def _begin_probe(circuit_breaker: CircuitBreaker | None, provider_id: str) -> bool:
    """Reserve a half-open try of `provider_id` (see `begin_probe`)."""
    return circuit_breaker is not None and circuit_breaker.begin_probe(provider_id)


def _end_probe(
    circuit_breaker: CircuitBreaker | None, provider_id: str, *, half_open: bool
) -> None:
    """End a half-open try of `provider_id`, if it was one (see `end_probe`)."""
    if half_open and circuit_breaker is not None:
        circuit_breaker.end_probe(provider_id)


def _default_alert(
    provider_id: str,
    err: Exception,
    *,
    fallback_to: str | None = None,
    fallback_deployment: str | None = None,
) -> None:
    """Default alert callback that logs a warning."""
    del fallback_deployment
    summary = _safe_err_summary(err)
    if fallback_to:
        LOGGER.warning(
            "Fallback activated: provider %s failed (%s), switching to %s",
            provider_id,
            summary,
            fallback_to,
        )
    else:
        LOGGER.error(
            "All providers failed. Last provider %s error: %s",
            provider_id,
            summary,
        )


class EmbeddingsUnavailableError(HomeAssistantError):
    """
    No embedding provider can answer for the memory store (#751, #857).

    Raised when none could be built at setup, and by the chain when the only
    members it could try are held until their build is checked: memory
    search falls back to recent memories, and a re-embed stops with every
    vector kept.
    """


class EmbeddingsCircuitOpenError(EmbeddingsUnavailableError):
    """
    Every embedding provider is held out by its circuit breaker; nothing was called.

    Refused at once between half-open tries (#881). Memory search falls back
    to recent memories as for any unavailable chain, but a re-embed does not
    stop: a provider is tried again within seconds, so it waits and tries
    again as it does after a failed call (#890).
    """


class EmbeddingsTimedOutError(EmbeddingsCircuitOpenError):
    """
    No embedding provider answered in time, or each is held after a timeout (#969).

    A provider that timed out is not tried again for
    `EMBEDDING_TIMEOUT_HOLD_S`, so one frozen server costs a conversation turn
    one wait, not one per search. Memory search falls back to recent
    memories, tool retrieval to keyword ranking, and the tool index is built
    again on a later pass instead of being marked failed.
    """


class ModelChainTimeoutError(HomeAssistantError, TimeoutError):
    """
    Every provider tried timed out.

    Still a TimeoutError, so callers keep their timeout handling (triage's
    timeout reason, the video analyzer's timeout count) now that the timeout
    fires inside the chain instead of around it (#828).
    """


class ProviderRefusedError(HomeAssistantError):
    """
    The chain refused the call at once; no provider was called.

    The outage was reported once already, when the provider stalled (#828)
    or its breaker opened (#881), and during an outage most calls end here.
    Callers that run per frame or per turn catch this one type and keep it
    quiet: a debug line or a warning with the reason, never a traceback or
    an error caption (#890).
    """


class ProviderStalledError(ProviderRefusedError):
    """
    Every usable provider in the chain is stalled; nothing was called.

    Not a TimeoutError: the call failed at once, and its message names the
    stalled provider so the user is told what is wrong (#828).
    """


class ProviderCircuitOpenError(ProviderRefusedError):
    """
    Every provider in the chain is held out by its circuit breaker; nothing was called.

    Refused at once between half-open tries (#881), or because another
    call's try closed the breakers after this call found them open (#890).
    """


_PROBE_PROMPT = "Reply with OK."


def _probe_call(model: Any) -> Callable[[], Awaitable[Any]]:
    """
    Return the stall probe for a provider: a tiny real request.

    It goes through the same sampling-param drop as live calls, so a model
    that rejects a configured parameter can still pass its probe.
    """

    def _probe() -> Awaitable[Any]:
        return ainvoke_dropping_unsupported_params(
            model, [HumanMessage(content=_PROBE_PROMPT)]
        )

    return _probe


def _chain_failed_error(kind: str, last_err: Exception | None) -> HomeAssistantError:
    """Return the error for a chain where every provider tried failed."""
    msg = f"All {kind} providers failed. Last error: {_safe_err_summary(last_err)}"
    if last_err is not None and is_timeout_error(last_err):
        return ModelChainTimeoutError(msg)
    return HomeAssistantError(msg)


def _chain_error(
    chain: list[tuple[Any, str, str]], kind: str, last_err: Exception | None
) -> Exception:
    """
    Return the error to raise when no member answered.

    A lone provider's own error, as before every model was wrapped (#828):
    callers keep its type and message. A real chain wraps the last error, and
    so does a lone provider whose error may hold the API key (h11 echoes a
    rejected header), since a caller's LOGGER.exception prints its causes.
    """
    if (
        len(chain) == 1
        and last_err is not None
        and not echoes_request_headers(last_err)
    ):
        return last_err
    error = _chain_failed_error(kind, last_err)
    error.__cause__ = _chain_cause(last_err)
    return error


def _chain_cause(last_err: Exception | None) -> Exception | None:
    """
    Return the error a chain's failure is raised from, None to keep it out.

    A connection error's causes can hold a rejected header's value, the API
    key (h11 echoes it), and a caller's LOGGER.exception prints the whole
    chain; the chain error's message already names the cause's type (#880).
    A timeout keeps its cause: it carries no request text, unless one in its
    chain echoes a header.
    """
    if last_err is not None and (
        echoes_request_headers(last_err)
        or (is_connection_error(last_err) and not is_timeout_error(last_err))
    ):
        return None
    return last_err


def _callable_members(
    chain: list[tuple[Any, str, str]],
    circuit_breaker: CircuitBreaker | None,
    stall_tracker: ProviderStallTracker | None,
) -> tuple[list[int], list[str]]:
    """
    Return the chain positions to try (not circuit-broken, not stalled).

    With none left, those held out only by their circuit breakers are tried
    anyway when due (#881), so a provider back after a network drop is used
    again within `HALF_OPEN_PROBE_INTERVAL_S`, not after the whole cooldown.
    Their ids come second: the caller reserves each as its try starts.
    """
    members: list[int] = []
    broken: list[int] = []
    for i, (_model, _deployment, provider_id) in enumerate(chain):
        if stall_tracker and stall_tracker.is_stalled(provider_id):
            LOGGER.debug("Provider %s is stalled; skipping.", provider_id)
            continue
        if circuit_breaker and not circuit_breaker.is_available(provider_id):
            LOGGER.debug("Provider %s is circuit-broken; skipping.", provider_id)
            broken.append(i)
            continue
        members.append(i)
    probes: list[str] = []
    if not members and broken and circuit_breaker:
        probes = circuit_breaker.due_for_probe([chain[i][2] for i in broken])
        members = [i for i in broken if chain[i][2] in probes]
    return members, probes


def _no_member_error(
    chain: list[tuple[Any, str, str]],
    kind: str,
    circuit_breaker: CircuitBreaker | None,
    stall_tracker: ProviderStallTracker | None,
) -> Exception:
    """
    Return the error for a call no member could be tried for.

    Stalled members are named as before (#828); otherwise the providers
    whose circuit breakers are open, and when one is tried again (#881), as
    a `ProviderCircuitOpenError` so callers can keep it quiet (#890).
    """
    if stalled := _stalled_chain_error(chain, stall_tracker):
        return stalled
    ids = [
        provider_id
        for _model, _deployment, provider_id in chain
        if circuit_breaker and not circuit_breaker.is_available(provider_id)
    ]
    if circuit_breaker is None:
        return _chain_error(chain, kind, None)
    if not ids:
        # Open when this call looked, closed since by another call's
        # half-open try answering: nothing was called, and the next call is
        # tried as usual (#890).
        msg = (
            f"No {kind} provider was tried: its providers' circuit breakers "
            "were open and have closed since. The next call is tried as usual."
        )
        return ProviderCircuitOpenError(msg)
    names = [stall_tracker.name(p) if stall_tracker else p for p in ids]
    hint = _retry_hint(circuit_breaker, ids)
    msg = (
        f"No {kind} provider was tried: {', '.join(names)} failed repeatedly, "
        f"so their circuit breakers are open. {hint[0].upper()}{hint[1:]}."
    )
    return ProviderCircuitOpenError(msg)


def _exhausted_error(
    wrapper: FallbackChatModel | FallbackVLM,
    kind: str,
    last_err: Exception | None,
    *,
    taken: bool,
) -> Exception:
    """Return the error for a call that went through its members unanswered."""
    if last_err is None and taken:
        # Every due member was taken by another call's try meanwhile (#881).
        return _no_member_error(
            wrapper.chain, kind, wrapper.circuit_breaker, wrapper.stall_tracker
        )
    return _chain_error(wrapper.chain, kind, last_err)


def _stalled_chain_error(
    chain: list[tuple[Any, str, str]],
    stall_tracker: ProviderStallTracker | None,
) -> ProviderStalledError | None:
    """
    Return the error for a chain whose only usable providers are stalled.

    Raised at once instead of waiting out another timeout, and it names the
    provider so the reply says what is wrong (#828).
    """
    if stall_tracker is None:
        return None
    names = [
        stall_tracker.name(provider_id)
        for _model, _deployment, provider_id in chain
        if stall_tracker.is_stalled(provider_id)
    ]
    if not names:
        return None
    msg = (
        f"Model provider {', '.join(names)} stopped answering. It is checked "
        "every minute and used again as soon as it answers."
    )
    return ProviderStalledError(msg)


def _budget_used_up(timeout_s: float | None) -> bool:
    """Return True when the caller's deadline leaves no time for a provider."""
    return timeout_s is not None and timeout_s <= 0


def _deadline(timeout_s: float | None) -> float | None:
    """Return the loop time a member's share of the budget runs out, or None."""
    if timeout_s is None:
        return None
    return asyncio.get_running_loop().time() + timeout_s


def _is_client_pool_timeout(err: BaseException) -> bool:
    """Return True for a timeout waiting on our own connection pool."""
    seen: BaseException | None = err
    for _ in range(_MAX_CAUSE_DEPTH):
        if seen is None:
            return False
        if isinstance(seen, _HTTP_POOL_TIMEOUTS):
            return True
        seen = seen.__cause__
    return False


def _probe_model(wrapper: FallbackChatModel | FallbackVLM, index: int) -> Any:
    """
    Return the model a stall probe should call for one chain member.

    A tool-bound chat member probes its pre-bind source: parameters baked
    into the binding cannot be dropped, so a model that rejects one could
    otherwise never pass its probe.
    """
    if isinstance(wrapper, FallbackChatModel) and index < len(
        wrapper._rebind_sources  # noqa: SLF001
    ):
        source = wrapper._rebind_sources[index]  # noqa: SLF001
        if source is not None:
            return source[0]
    return wrapper.chain[index][0]


def _raise_if_stopped(err: BaseException | None) -> None:
    """
    Re-raise a stop that the provider client reported as an ordinary error.

    Cancelling the caller mid-call can come back from the provider client as
    a timeout or connection error. Taking that for a failed provider tried the
    next one, carried a stopping Sentinel run (or a cancelled chat turn) on
    into another call, and counted the stop against the provider's breaker
    (#985). The chain's own member timeout calls ``uncancel()`` before its
    TimeoutError gets here, so it is not mistaken for a stop.
    """
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        # Never chain an error that may carry an echoed API key (h11).
        raise asyncio.CancelledError from (None if echoes_request_headers(err) else err)


def _handle_member_failure(  # noqa: PLR0913
    wrapper: FallbackChatModel | FallbackVLM,
    kind: str,
    members: list[int],
    pos: int,
    err: Exception,
    *,
    started: float,
    deadline: float | None,
    split: bool,
    half_open: bool = False,
    took_the_rest: bool = False,
) -> bool:
    """
    Log and count a failed member; announce the provider tried next.

    Returns True when the call should stop here: the budget was not split and
    this member used it up, so the next provider would get only the margin.
    The same holds for a member given all that was left ahead of the ones
    this turn could not reach (`took_the_rest`): one of those refusing in the
    margin would replace this member's timeout as the call's error.
    A failed half-open try (#881) is logged at debug, since its breaker
    opening was logged already and an outage would repeat it every few
    seconds, unless the provider lacks the model; it leaves the cooldown as
    it was, so a provider is not skipped longer for having been tried.
    """
    i = members[pos]
    _model, _deployment, provider_id = wrapper.chain[i]
    lone = len(wrapper.chain) == 1
    now = asyncio.get_running_loop().time()
    spent = (not split or took_the_rest) and deadline is not None and now >= deadline
    if lone:
        # A lone provider's caller reports the error, as it did before every
        # model was wrapped (#828); there is no next provider to announce.
        LOGGER.debug(
            "%s failed for provider %s: %s",
            kind,
            provider_id,
            _safe_err_summary(err),
        )
    elif half_open and not is_model_not_found(err):
        LOGGER.debug(
            "%s half-open try of provider %s failed: %s",
            kind,
            provider_id,
            _safe_err_summary(err),
        )
    else:
        _log_provider_failure(kind, provider_id, i + 1, len(wrapper.chain), err)
    if wrapper.circuit_breaker and not half_open:
        wrapper.circuit_breaker.record_failure(provider_id)
    scope = _open_turn()
    if (
        scope is not None
        and not lone
        and never_connected(err)
        and started >= scope.answered_at.get(provider_id, 0.0)
    ):
        scope.unreachable.add(provider_id)
    if wrapper.stall_tracker is not None and never_connected(err):
        # A lone provider's attempts count too: another feature's chain may
        # have a fallback for it.
        wrapper.stall_tracker.record_unreachable(provider_id, started=started)
    # Only a long wait is evidence of a hang: a slow model missing a short
    # Sentinel deadline, or our own connection pool timing out, is not a
    # stalled provider.
    if (
        wrapper.stall_tracker is not None
        and is_timeout_error(err)
        and not _is_client_pool_timeout(err)
        and counts_as_stall_evidence(now - started)
    ):
        wrapper.stall_tracker.record_timeout(
            provider_id, _probe_call(_probe_model(wrapper, i))
        )
    if lone or spent or half_open:
        return spent
    next_provider = wrapper.chain[members[pos + 1]] if pos + 1 < len(members) else None
    wrapper.alert_callback(
        provider_id,
        err,
        fallback_to=next_provider[2] if next_provider else None,
        fallback_deployment=next_provider[1] if next_provider else None,
    )
    return False


def _record_answer(
    circuit_breaker: CircuitBreaker | None,
    stall_tracker: ProviderStallTracker | None,
    provider_id: str,
) -> None:
    """Clear failure state for a provider that answered."""
    if circuit_breaker:
        circuit_breaker.record_success(provider_id)
    if stall_tracker:
        stall_tracker.record_success(provider_id)
    # It answered, whichever chain asked: the turn tries it in place again.
    scope = _open_turn()
    if scope is not None:
        scope.unreachable.discard(provider_id)
        scope.answered_at[provider_id] = asyncio.get_running_loop().time()


class FallbackChatModel:
    """Chainable chat model that falls back through a list of providers."""

    def __init__(
        self,
        chain: list[tuple[Any, str, str]],
        circuit_breaker: CircuitBreaker | None = None,
        alert_callback: Any | None = None,
        config: dict[str, Any] | None = None,
        stall_tracker: ProviderStallTracker | None = None,
    ) -> None:
        """
        Initialize fallback chat model.

        :param chain: List of (model_instance, deployment, provider_id).
        :param circuit_breaker: Optional CircuitBreaker instance.
        :param alert_callback: Callable(provider_id, error, fallback_to=None).
        :param config: Internal config dict (used for with_config chaining).
        :param stall_tracker: Shared per-provider stall state (#828).
        """
        self.chain = chain
        self.circuit_breaker = circuit_breaker
        self.stall_tracker = stall_tracker
        self.alert_callback = alert_callback or _default_alert
        self._config = config or {}
        # Parallel to chain after bind_tools: (pre-bind model, tools, kwargs)
        # per provider, so a sampling-param 400 can rebind THAT provider with
        # default sampling instead of failing over (bind_tools bakes sampling
        # params into a concrete binding the config-drop retry can't reach).
        self._rebind_sources: list[tuple[Any, list[Any], dict[str, Any]] | None] = []

    @property
    def config(self) -> dict[str, Any]:
        """Return internal config dict (for video_analyzer compat)."""
        return self._config

    def bind_tools(
        self,
        tools: list[Any],
        *,
        tools_for_member: Callable[[Any, list[Any]], list[Any]] | None = None,
        **kwargs: Any,
    ) -> FallbackChatModel:
        """
        Return a new FallbackChatModel with tools bound to each model.

        Members can be different providers with different schema rules, so
        ``tools_for_member(model, tools)`` may reshape the list per member.
        """
        bound_chain: list[tuple[Any, str, str]] = []
        rebind_sources: list[tuple[Any, list[Any], dict[str, Any]] | None] = []
        for model, deployment, provider_id in self.chain:
            if hasattr(model, "bind_tools"):
                member_tools = (
                    tools_for_member(model, tools) if tools_for_member else tools
                )
                bound_chain.append(
                    (model.bind_tools(member_tools, **kwargs), deployment, provider_id)
                )
                rebind_sources.append((model, list(member_tools), dict(kwargs)))
            else:
                bound_chain.append((model, deployment, provider_id))
                rebind_sources.append(None)
        bound = FallbackChatModel(
            bound_chain,
            self.circuit_breaker,
            self.alert_callback,
            dict(self._config),
            self.stall_tracker,
        )
        bound._rebind_sources = rebind_sources
        return bound

    async def _retry_with_default_sampling(
        self,
        index: int,
        err: Exception,
        input_data: LanguageModelInput,
        config: dict[str, Any] | None,
        **kwargs: Any,
    ) -> BaseMessage | None:
        """
        Rebind one provider without rejected sampling params and retry it.

        Returns the result on success, or None when this error is not a
        sampling-param rejection or the provider has no pre-bind source. A
        rebound call that fails raises its own error, so the chain handles
        what actually happened (a timeout counts toward a stall) instead of
        the stale rejection.
        """
        if unsupported_sampling_param_in_chain(err) is None:
            return None
        source = (
            self._rebind_sources[index] if index < len(self._rebind_sources) else None
        )
        if source is None:
            return None
        src_model, tools, tool_kwargs = source
        provider_id = self.chain[index][2]

        def _rebuild() -> Any:
            stripped = src_model.with_config(
                config={"configurable": dict.fromkeys(DROPPABLE_SAMPLING_PARAMS)}
            )
            return stripped.bind_tools(tools, **tool_kwargs)

        rebound = await asyncio.to_thread(_rebuild)
        result = await rebound.ainvoke(
            adapt_system_message_for_model(rebound, input_data), config, **kwargs
        )
        _raise_for_retryable_empty_response(result)
        LOGGER.warning(
            "Provider %s rejected an unsupported sampling parameter with tools "
            "bound; retried with provider-default sampling parameters.",
            provider_id,
        )
        return result

    def with_config(
        self, config: dict[str, Any] | None = None, **kwargs: Any
    ) -> FallbackChatModel:
        """Return a new FallbackChatModel with merged config."""
        merged = _merge_config(self._config, config)
        wrapped_chain: list[tuple[Any, str, str]] = []
        for model, deployment, provider_id in self.chain:
            if hasattr(model, "with_config"):
                wrapped_chain.append(
                    (
                        model.with_config(_merge_model_config(model, config), **kwargs),
                        deployment,
                        provider_id,
                    )
                )
            else:
                wrapped_chain.append((model, deployment, provider_id))
        return FallbackChatModel(
            wrapped_chain,
            self.circuit_breaker,
            self.alert_callback,
            merged,
            self.stall_tracker,
        )

    async def ainvoke(
        self,
        input_data: LanguageModelInput,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> BaseMessage:
        """
        Invoke the chat model chain, falling back on retryable failures.

        Each provider gets its share of the caller's budget (see
        ``member_timeout``), so a hung one times out here, is counted toward a
        stall, and the next provider still has time to answer (#828).
        """
        members, probes = _callable_members(
            self.chain, self.circuit_breaker, self.stall_tracker
        )
        if not members:
            raise _no_member_error(
                self.chain, "LLM", self.circuit_breaker, self.stall_tracker
            )
        members, sharing = _unreachable_last(self, members, probes)
        last_err: Exception | None = None
        split = budget_is_split()
        taken = False
        for pos, i in enumerate(members):
            model, _deployment, provider_id = self.chain[i]
            timeout_s = member_timeout(last=pos >= sharing - 1)
            if _budget_used_up(timeout_s):
                break
            # Closed meanwhile by another call's answer: tried as usual.
            half_open = provider_id in probes and _held_open(
                self.circuit_breaker, provider_id
            )
            if half_open and not _begin_probe(self.circuit_breaker, provider_id):
                taken = True  # Another call is trying it (#881).
                continue
            # The sampling-param retry below shares this member's deadline.
            deadline = _deadline(timeout_s)
            started = asyncio.get_running_loop().time()
            try:
                async with asyncio.timeout_at(deadline):
                    result = await ainvoke_dropping_unsupported_params(
                        # Members can be different providers; shape the system
                        # message for the one actually being called.
                        model,
                        adapt_system_message_for_model(model, input_data),
                        config,
                        **kwargs,
                    )
                _raise_for_retryable_empty_response(result)
            except Exception as err:
                _raise_if_stopped(err)
                failure: Exception = err
                try:
                    async with asyncio.timeout_at(deadline):
                        rebind_result = await self._retry_with_default_sampling(
                            i, err, input_data, config, **kwargs
                        )
                except Exception as retry_err:  # noqa: BLE001
                    _raise_if_stopped(retry_err)
                    # The rebound request's own failure, not the rejection
                    # that prompted it (#828).
                    rebind_result = None
                    failure = retry_err
                if rebind_result is not None:
                    _record_answer(
                        self.circuit_breaker, self.stall_tracker, provider_id
                    )
                    return rebind_result
                last_err = failure
                if not _is_retryable(failure):
                    _raise_if_header_echo(failure, "Model call")
                    if failure is err:
                        raise
                    raise failure from err
                if _handle_member_failure(
                    self,
                    "Model call",
                    members,
                    pos,
                    failure,
                    started=started,
                    deadline=deadline,
                    split=split,
                    half_open=half_open,
                    took_the_rest=sharing < len(members) and pos == sharing - 1,
                ):
                    break
                continue
            else:
                _record_answer(self.circuit_breaker, self.stall_tracker, provider_id)
                return result
            finally:
                _end_probe(self.circuit_breaker, provider_id, half_open=half_open)

        raise _exhausted_error(self, "LLM", last_err, taken=taken)

    async def astream(
        self,
        _input_data: LanguageModelInput,
        _config: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> AsyncIterator[BaseMessage]:
        """Raise: astream cannot safely retry mid-stream — use ainvoke."""
        msg = "Use ainvoke; astream is not safe with fallback chains"
        raise NotImplementedError(msg)
        yield  # type: ignore[unreachable]


class FallbackVLM:
    """Fallback wrapper for VLM image analysis."""

    def __init__(
        self,
        chain: list[tuple[Any, str, str]],
        circuit_breaker: CircuitBreaker | None = None,
        alert_callback: Any | None = None,
        config: dict[str, Any] | None = None,
        stall_tracker: ProviderStallTracker | None = None,
    ) -> None:
        """Initialize fallback VLM wrapper."""
        self.chain = chain
        self.circuit_breaker = circuit_breaker
        self.stall_tracker = stall_tracker
        self.alert_callback = alert_callback or _default_alert
        self._config = config or {}

    @property
    def config(self) -> dict[str, Any]:
        """Return internal config dict."""
        return self._config

    def with_config(
        self, config: dict[str, Any] | None = None, **kwargs: Any
    ) -> FallbackVLM:
        """Return a new FallbackVLM with config applied to each model."""
        merged = _merge_config(self._config, config)
        wrapped_chain: list[tuple[Any, str, str]] = []
        for model, deployment, provider_id in self.chain:
            if hasattr(model, "with_config"):
                wrapped_chain.append(
                    (
                        model.with_config(_merge_model_config(model, config), **kwargs),
                        deployment,
                        provider_id,
                    )
                )
            else:
                wrapped_chain.append((model, deployment, provider_id))
        return FallbackVLM(
            wrapped_chain,
            self.circuit_breaker,
            self.alert_callback,
            merged,
            self.stall_tracker,
        )

    async def ainvoke(
        self,
        input_data: Any,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> BaseMessage:
        """Invoke the VLM chain, falling back on retryable failures (see chat)."""
        members, probes = _callable_members(
            self.chain, self.circuit_breaker, self.stall_tracker
        )
        if not members:
            raise _no_member_error(
                self.chain, "VLM", self.circuit_breaker, self.stall_tracker
            )
        members, sharing = _unreachable_last(self, members, probes)
        last_err: Exception | None = None
        split = budget_is_split()
        taken = False
        for pos, i in enumerate(members):
            model, _deployment, provider_id = self.chain[i]
            timeout_s = member_timeout(last=pos >= sharing - 1)
            if _budget_used_up(timeout_s):
                break
            # Closed meanwhile by another call's answer: tried as usual.
            half_open = provider_id in probes and _held_open(
                self.circuit_breaker, provider_id
            )
            if half_open and not _begin_probe(self.circuit_breaker, provider_id):
                taken = True  # Another call is trying it (#881).
                continue
            deadline = _deadline(timeout_s)
            started = asyncio.get_running_loop().time()
            try:
                async with asyncio.timeout_at(deadline):
                    result = await ainvoke_dropping_unsupported_params(
                        model, input_data, config, **kwargs
                    )
            except Exception as err:
                _raise_if_stopped(err)
                last_err = err
                if not _is_retryable(err):
                    _raise_if_header_echo(err, "VLM call")
                    raise
                if _handle_member_failure(
                    self,
                    "VLM call",
                    members,
                    pos,
                    err,
                    started=started,
                    deadline=deadline,
                    split=split,
                    half_open=half_open,
                    took_the_rest=sharing < len(members) and pos == sharing - 1,
                ):
                    break
                continue
            else:
                # The breaker's success was never recorded for VLM calls; the
                # stall tracker needs it to clear a provider that answers.
                _record_answer(self.circuit_breaker, self.stall_tracker, provider_id)
                return result
            finally:
                _end_probe(self.circuit_breaker, provider_id, half_open=half_open)

        raise _exhausted_error(self, "VLM", last_err, taken=taken)


def with_member_configurable(
    model: Any,
    configurable_for: Callable[[Any, str], dict[str, Any]],
    deployment: str,
) -> Any:
    """
    Bind per-call configurable values, member by member for a chain.

    ``configurable_for(member, member_deployment)`` returns the values for one
    model. A chain wrapper's own ``config`` is empty, so values read from it
    would miss each member's settings (its model name, whether it has a
    ``reasoning`` field); this reads and binds each member's own instead.
    A bare model uses *deployment*. The values merge into each model's own
    config: LangChain's ``with_config`` on a configurable model replaces it,
    which would drop its model name and context.
    """
    if isinstance(model, (FallbackChatModel, FallbackVLM)):
        chain = [
            (
                member.with_config(
                    config=_merge_model_config(
                        member,
                        {"configurable": configurable_for(member, member_deployment)},
                    )
                ),
                member_deployment,
                provider_id,
            )
            for member, member_deployment, provider_id in model.chain
        ]
        if isinstance(model, FallbackVLM):
            return FallbackVLM(
                chain,
                model.circuit_breaker,
                model.alert_callback,
                dict(model.config),
                model.stall_tracker,
            )
        wrapped = FallbackChatModel(
            chain,
            model.circuit_breaker,
            model.alert_callback,
            dict(model.config),
            model.stall_tracker,
        )
        # Keep the sampling-param rebind working: each pre-bind source gets
        # the values its bound member got.
        wrapped._rebind_sources = [  # noqa: SLF001
            None
            if source is None
            else (
                source[0].with_config(
                    config=_merge_model_config(
                        source[0],
                        {
                            "configurable": configurable_for(
                                source[0], model.chain[index][1]
                            )
                        },
                    )
                ),
                source[1],
                source[2],
            )
            for index, source in enumerate(model._rebind_sources)  # noqa: SLF001
        ]
        return wrapped
    return model.with_config(
        config=_merge_model_config(
            model, {"configurable": configurable_for(model, deployment)}
        )
    )


# How long one embedding provider may take to answer a call, before the next
# one is tried (#969). The Ollama client limits only the connect, so a server
# that took the connection and never answered (a process frozen by
# `kill -STOP`, a host swapping hard, a suspended VM) held the call, and the
# conversation turn searching its tools and memories, with no end. An embedding
# answers in well under a second; this leaves room for loading the model into
# memory first. That took 22 s on a 12 GB GPU and more than the first limit of
# 30 s right after a restart, with other models loading (#1151), so a frozen
# server with no fallback now costs a minute, again each time its hold below
# has run out. A call with many texts gets more time for each. A call through
# the store runs in the store's own task, so a caller's shorter limit only
# stops it waiting. A direct caller with a limit no longer than this (the
# camera caption scan, the embedding-size probe) cancels the call itself:
# there the next provider is not tried and no hold starts (TODOS.md).
EMBEDDING_CALL_TIMEOUT_S = 60.0
EMBEDDING_TIMEOUT_PER_TEXT_S = 0.25
# How long a provider that timed out is skipped (#969). A turn makes several
# searches one after another, and a lone provider has no circuit breaker; the
# breaker of a longer chain needs three failures within its 60 s window, which
# timeouts a minute apart never reach. Without the hold every search waited out a
# frozen server again.
EMBEDDING_TIMEOUT_HOLD_S = 60.0


def _embedding_timeout(texts: int) -> float:
    """Return how long one provider may take to embed `texts` texts."""
    return EMBEDDING_CALL_TIMEOUT_S + EMBEDDING_TIMEOUT_PER_TEXT_S * texts


async def _within[T](call: Awaitable[T], timeout_s: float) -> T:
    """
    Await `call`, raising TimeoutError with how long it waited if it runs over.

    ``asyncio.timeout`` uncancels the task when its own deadline fires, so the
    stop check in the chain does not take this for the caller stopping.
    """
    timeout = asyncio.timeout(timeout_s)
    try:
        async with timeout:
            return await call
    except Exception:
        # Before the deadline: the provider's own error, with its cause. After
        # it, a timeout, whatever the client turned the cancel into (#985).
        if not timeout.expired():
            raise
        msg = f"No answer within {timeout_s:.0f} s"
        raise TimeoutError(msg) from None


class FallbackEmbeddings:
    """Fallback wrapper for embedding models."""

    def __init__(
        self,
        chain: list[tuple[Any, str, str]],
        circuit_breaker: CircuitBreaker | None = None,
        switch_callback: Callable[[str, str], None] | None = None,
        removed_callback: Callable[[str, str], None] | None = None,
    ) -> None:
        """
        Initialize fallback embeddings wrapper.

        ``switch_callback(previous, current)`` runs when a call succeeds on
        another provider than the last one; ``removed_callback(removed,
        current)`` when `remove_provider` drops the active one (#860), where
        a "fell back" notice would be wrong.
        """
        self.chain = chain
        self.circuit_breaker = circuit_breaker
        self.switch_callback = switch_callback
        self.removed_callback = removed_callback
        self._active_provider_id = chain[0][2] if chain else None
        # Providers that answered an embedding call since the build watch last
        # found them on the store's build: the store embeds a save and a
        # search alike, so any of them may have written vectors (#860).
        # In memory only; a member held by `hold_until_verified` answers
        # nothing before its build is checked, so a reload loses no write of
        # an unchecked build (#857).
        self.served: set[str] = set()
        # Calls answered per member, to tell whether one landed during a read.
        self.served_calls: Counter[str] = Counter()
        # Members whose build nobody compared with the store's: skipped until
        # the verifier admits them (#857).
        self._unverified: set[str] = set()
        self._verifier: Callable[[str], Awaitable[bool]] | None = None
        self._admitted_callback: Callable[[str], None] | None = None
        self._verify_locks: dict[str, asyncio.Lock] = {}
        self._verify_after: dict[str, float] = {}
        # Admitted against the store's record, the primary's build unknown.
        self._by_record: set[str] = set()
        # Bumped each time a member is held again, for the calls on it.
        self._admissions: dict[str, int] = {}
        # Members skipped until this monotonic time after a timeout (#969).
        self._timed_out_until: dict[str, float] = {}

    def _is_member(self, provider_id: str) -> bool:
        return any(item[2] == provider_id for item in self.chain)

    def hold_until_verified(
        self,
        provider_ids: Iterable[str],
        verifier: Callable[[str], Awaitable[bool]],
        *,
        admitted_callback: Callable[[str], None] | None = None,
    ) -> None:
        """
        Keep `provider_ids` from answering until `verifier` admits each (#857).

        For Ollama embedding fallbacks whose build setup could not compare
        with the primary's: one holding another build would write its vectors
        into the store unnoticed. Before such a member's first call the
        verifier reads its build; True admits it for good, False skips it for
        this call and, unless it was removed meanwhile, for the next
        `_VERIFY_RETRY_S`. `admitted_callback(provider_id)` runs once per
        member each time it is admitted, whoever admits it: again after
        `hold_again`, so it must not mind a second call.
        """
        self._verifier = verifier
        self._admitted_callback = admitted_callback
        self._unverified.update(p for p in provider_ids if self._is_member(p))

    def verify_provider(self, provider_id: str, *, by_record: bool = False) -> None:
        """
        Admit a held member whose build was found to be the store's (#857).

        `by_record`: compared with the build the store's record names, the
        primary's being unknown; `revoke_record_admissions` holds it again
        once the primary's build is known.
        """
        if provider_id not in self._unverified:
            return
        self._unverified.discard(provider_id)
        if by_record:
            self._by_record.add(provider_id)
        else:
            self._by_record.discard(provider_id)
        if self._admitted_callback is not None and self._is_member(provider_id):
            self._admitted_callback(provider_id)

    def revoke_record_admissions(self) -> None:
        """Hold again the members admitted against the store's record (#857)."""
        for provider_id in tuple(self._by_record):
            self.hold_again(provider_id)
        self._by_record.clear()

    def hold_again(self, provider_id: str) -> None:
        """
        Hold an admitted member again until its build is checked anew (#857).

        For one admitted against a reference that was since replaced (the
        store's record, before the primary's build was known) and whose build
        cannot be read now to compare with the new one.
        """
        if self._verifier is None or not self._is_member(provider_id):
            return
        self._unverified.add(provider_id)
        self._verify_after.pop(provider_id, None)
        # A call already on it discards its answer (see `_held_meanwhile`).
        self._admissions[provider_id] = self._admissions.get(provider_id, 0) + 1

    @property
    def unverified(self) -> frozenset[str]:
        """Members held out until their build is checked."""
        return frozenset(self._unverified)

    @property
    def record_admitted(self) -> frozenset[str]:
        """Members admitted against the store's record, held again later (#873)."""
        return frozenset(self._by_record)

    async def recheck_held(self) -> None:
        """
        Check every held member's build now, not at its next call (#873).

        For when the reference it is compared with changed (the primary's
        build was read), so a hold ends without waiting for a primary outage.
        A refusal a moment ago, even one landing while this waits for a check
        in flight, does not skip it.
        """
        for provider_id in tuple(self._unverified):
            await self._admitted(provider_id, force=True)

    async def _admitted(self, provider_id: str, *, force: bool = False) -> bool:
        """
        Return True if `provider_id` may answer; check a held one's build first.

        `force` checks it even if it was refused a moment ago.
        """
        if provider_id not in self._unverified:
            return True
        if not force and monotonic() < self._verify_after.get(provider_id, 0.0):
            # Refused a moment ago: no wait on a check in flight either.
            return False
        lock = self._verify_locks.setdefault(provider_id, asyncio.Lock())
        async with lock:
            if provider_id not in self._unverified:
                return self._is_member(provider_id)
            if self._verifier is None or (
                not force and monotonic() < self._verify_after.get(provider_id, 0.0)
            ):
                return False
            try:
                admitted = await self._verifier(provider_id)
            except Exception as err:  # noqa: BLE001 - held, never let in blind
                # A stop the database driver turned into an error is not a
                # failed check: no warning, no later retry time (#985).
                _raise_if_stopped(err)
                LOGGER.warning(
                    "Could not check the build of embedding provider %s (%s); it "
                    "stays held.",
                    provider_id,
                    _safe_err_summary(err),
                )
                admitted = False
            if not admitted:
                # The real check catches a driver's converted cancel itself
                # and answers "not verified": a stop, not a result (#985).
                _raise_if_stopped(None)
            if admitted and self._is_member(provider_id):
                self.verify_provider(provider_id)
                return True
            self._verify_after[provider_id] = monotonic() + _VERIFY_RETRY_S
            return False

    def _is_open(self, provider_id: str, probes: Collection[str] = ()) -> bool:
        """
        Return True if the circuit breaker holds `provider_id` out of a call.

        A chain down to one member is the unwrapped provider setup would have
        built (#860): it is tried every time, breaker or not, so a removal
        does not leave a recovered primary skipped for the cooldown. `probes`
        are the members `_through_chain` picked for a half-open try in this
        call (#881): they are tried.
        """
        return (
            provider_id not in probes
            and len(self.chain) > 1
            and self.circuit_breaker is not None
            and not self.circuit_breaker.is_available(provider_id)
        )

    def _probe_candidates(self, chain: list[tuple[Any, str, str]]) -> list[str]:
        """
        Return the members a call may try although their breakers are open.

        Only when no other member could be called (#881): each is held out by
        its breaker or held until its build is checked (#857). A held member
        is left out, since it is refused before it is called, and must not
        hold back a try of the others: a primary whose breaker opened beside
        a held fallback is the common case. As for the chat chain, a provider
        back after a network drop is then used again within
        `HALF_OPEN_PROBE_INTERVAL_S`, the active one first so recovery does
        not switch the store's.
        """
        if self.circuit_breaker is None or len(self.chain) <= 1:
            return []
        candidates: list[str] = []
        for _model, _deployment, provider_id in chain:
            if (
                not self._is_member(provider_id)
                or provider_id in self._unverified
                or self._timed_out(provider_id)  # Held after a timeout (#969).
            ):
                continue
            if not self._is_open(provider_id):
                return []
            candidates.append(provider_id)
        return candidates

    @staticmethod
    def _all_failed(
        last_err: Exception | None,
        skipped: list[str],
        held: list[str],
        retry: str | None = None,
    ) -> str:
        held_reason = (
            "the build of the model on "
            + ", ".join(held)
            + " is not yet known to match the memory store's"
        )
        if last_err is not None:
            return (
                "All embedding providers failed. Last error: "
                f"{_safe_err_summary(last_err)}"
                + (f"; not tried because {held_reason}" if held else "")
            )
        reasons = []
        if skipped:
            reasons.append(
                "the circuit breaker is open for "
                + ", ".join(skipped)
                + (f" ({retry})" if retry else "")
            )
        if held:
            reasons.append(held_reason)
        if reasons:
            return "No embedding provider was tried: " + "; ".join(reasons)
        return "No embedding provider is left in the chain"

    def _chain_error(
        self, last_err: Exception | None, skipped: list[str], held: list[str]
    ) -> HomeAssistantError:
        """Return the error for a call no member answered."""
        candidates = self._probe_candidates(self._ordered_chain())
        retry = (
            _retry_hint(self.circuit_breaker, candidates, in_turn=True)
            if candidates and self.circuit_breaker is not None
            else None
        )
        msg = self._all_failed(last_err, skipped, held, retry)
        if held or (last_err is None and not skipped):
            # A member held until its build is checked, or none left: the
            # store's embeddings are unavailable, not failing.
            return EmbeddingsUnavailableError(msg)
        if last_err is None:
            # Every member held out by its breaker between tries, or being
            # tried by another call: nothing failed this call, so memory
            # search falls back to recent memories without a traceback, and
            # a re-embed waits for the next try instead of stopping (#890).
            return EmbeddingsCircuitOpenError(msg)
        return HomeAssistantError(msg)

    def _held_meanwhile(self, label: str, provider_id: str, admission: int) -> bool:
        """Return True, logging it, if the member was held again meanwhile (#857)."""
        if self._admissions.get(provider_id, 0) == admission:
            return False
        LOGGER.warning(
            "%s on embedding provider %s discarded: it was held again while "
            "the call ran, until its build is checked anew.",
            label,
            provider_id,
        )
        return True

    def _removed_meanwhile(self, label: str, provider_id: str) -> bool:
        """Return True, logging it, if the provider left the chain meanwhile (#860)."""
        if self._is_member(provider_id):
            return False
        LOGGER.warning(
            "%s: provider %s was removed from the embedding chain while it "
            "answered; its result is discarded.",
            label,
            provider_id,
        )
        return True

    def _ordered_chain(self) -> list[tuple[Any, str, str]]:
        """Return chain with the active provider first."""
        if self._active_provider_id is None:
            return self.chain
        active = [item for item in self.chain if item[2] == self._active_provider_id]
        inactive = [item for item in self.chain if item[2] != self._active_provider_id]
        if inactive and active and active[0][2] != self.chain[0][2]:
            LOGGER.debug(
                "Using sticky embedding provider %s first; configured primary "
                "provider %s will not be retried until the integration is reloaded.",
                active[0][2],
                self.chain[0][2],
            )
        return [*active, *inactive]

    def remove_provider(self, provider_id: str) -> bool:
        """
        Drop a provider from the chain; True if it was in it.

        For an embedding fallback found, after setup, to hold another build
        of the model (#860). If it was the active provider, the chain goes
        back to its first remaining member and the removed callback runs, so
        the tool index its vectors filled is rebuilt. A call in flight on it
        skips it from here on and discards an answer it already gave.
        """
        kept = [item for item in self.chain if item[2] != provider_id]
        if len(kept) == len(self.chain):
            return False
        self.chain = kept
        self._unverified.discard(provider_id)
        self._by_record.discard(provider_id)
        self._timed_out_until.pop(provider_id, None)
        if self._active_provider_id == provider_id:
            self._active_provider_id = kept[0][2] if kept else None
            if self._active_provider_id is not None and self.removed_callback:
                self.removed_callback(provider_id, self._active_provider_id)
        return True

    def _record_success(self, provider_id: str) -> None:
        """Record the provider used successfully for future embedding calls."""
        if self.circuit_breaker:
            self.circuit_breaker.record_success(provider_id)
        self._timed_out_until.pop(provider_id, None)
        self.served.add(provider_id)
        self.served_calls[provider_id] += 1
        previous_provider_id = self._active_provider_id
        self._active_provider_id = provider_id
        if previous_provider_id and previous_provider_id != provider_id:
            LOGGER.warning(
                "Embedding provider switched from %s to %s. Existing vector "
                "indexes may be stale and should be rebuilt.",
                previous_provider_id,
                provider_id,
            )
            if self.switch_callback:
                self.switch_callback(previous_provider_id, provider_id)

    async def _aembed_documents(
        self, model: Any, texts: list[str]
    ) -> list[list[float]]:
        """Embed documents with provider-specific dimensionality normalization."""
        if isinstance(model, GoogleGenerativeAIEmbeddings):
            return await model.aembed_documents(
                texts, output_dimensionality=EMBEDDING_MODEL_DIMS
            )
        return await model.aembed_documents(texts)

    async def _aembed_query(self, model: Any, text: str) -> list[float]:
        """Embed a query with provider-specific dimensionality normalization."""
        if isinstance(model, GoogleGenerativeAIEmbeddings):
            return (await self._aembed_documents(model, [text]))[0]
        return await model.aembed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents through the fallback chain."""
        return await self._through_chain(
            "Embedding call",
            lambda model: self._aembed_documents(model, texts),
            _embedding_timeout(len(texts)),
        )

    async def aembed_query(self, text: str) -> list[float]:
        """Embed a query through the fallback chain."""
        return await self._through_chain(
            "Embedding query",
            lambda model: self._aembed_query(model, text),
            _embedding_timeout(1),
        )

    def _record_failure(
        self,
        label: str,
        provider_id: str,
        err: Exception,
        place: tuple[int, int],
        *,
        half_open: bool,
    ) -> bool:
        """
        Log and count a member's retryable failure (see chat's).

        Return True for a timeout, which holds the member (#969).
        """
        if half_open and not is_model_not_found(err):
            # Its breaker opening was logged; an outage repeats this (#881).
            LOGGER.debug(
                "%s half-open try of provider %s failed: %s",
                label,
                provider_id,
                _safe_err_summary(err),
            )
        else:
            _log_provider_failure(label, provider_id, *place, err)
        if self.circuit_breaker and not half_open:
            self.circuit_breaker.record_failure(provider_id)
        if not is_timeout_error(err):
            return False
        # Skipped for a while, lone or not: see EMBEDDING_TIMEOUT_HOLD_S.
        self._timed_out_until[provider_id] = monotonic() + EMBEDDING_TIMEOUT_HOLD_S
        return True

    async def _through_chain[T](
        self, label: str, call: Callable[[Any], Awaitable[T]], timeout_s: float
    ) -> T:
        """
        Run `call` on each member in turn until one answers.

        Each member has `timeout_s` to answer. A timeout is a failure like a
        refused connection: it is counted toward the member's breaker and the
        next member is tried. The member is then skipped for
        `EMBEDDING_TIMEOUT_HOLD_S`; when no member answered, see
        `_unanswered_error` for when that is `EmbeddingsTimedOutError` (#969).
        """
        chain = self._ordered_chain()
        # Members to try although their breakers are open (#881).
        probes = (
            self.circuit_breaker.due_for_probe(
                self._probe_candidates(chain), in_turn=True
            )
            if self.circuit_breaker
            else []
        )
        last_err: Exception | None = None
        failed_providers: list[str] = []
        skipped: list[str] = []
        held: list[str] = []
        timed_out: list[str] = []  # This call's members that timed out.
        for i, (model, _deployment, provider_id) in enumerate(chain):
            # The chain can lose a member while this call runs (#860).
            if not self._is_member(provider_id):
                continue
            if self._is_open(provider_id, probes) or self._timed_out(provider_id):
                skipped.append(provider_id)
                continue
            if not await self._admitted(provider_id):
                held.append(provider_id)
                continue
            # Closed meanwhile by another call's answer: tried as usual.
            half_open = provider_id in probes and self._is_open(provider_id)
            if half_open and not _begin_probe(self.circuit_breaker, provider_id):
                skipped.append(provider_id)  # Another call is trying it.
                continue
            admission = self._admissions.get(provider_id, 0)
            try:
                result = await _within(call(model), timeout_s)
            except Exception as err:
                _raise_if_stopped(err)
                last_err = err
                if not _is_retryable(err):
                    _raise_if_header_echo(err, "Embedding call")
                    raise
                (
                    timed_out
                    if self._record_failure(
                        label,
                        provider_id,
                        err,
                        (i + 1, len(chain)),
                        half_open=half_open,
                    )
                    else failed_providers
                ).append(provider_id)
                continue
            else:
                if self._removed_meanwhile(label, provider_id):
                    continue
                if self._held_meanwhile(label, provider_id, admission):
                    held.append(provider_id)
                    continue
                if failed_providers or timed_out:
                    LOGGER.warning(
                        "Embedding fallback activated: provider %s succeeded "
                        "after failed provider(s): %s",
                        provider_id,
                        ", ".join(failed_providers + timed_out),
                    )
                self._record_success(provider_id)
                return result
            finally:
                _end_probe(self.circuit_breaker, provider_id, half_open=half_open)

        raise self._unanswered_error(
            last_err, failed_providers, skipped, held, timed_out
        ) from _chain_cause(last_err)

    def _timed_out(self, provider_id: str) -> bool:
        """Return True while a member is skipped after a timeout (#969)."""
        return self._timed_out_until.get(provider_id, 0.0) > monotonic()

    def _unanswered_error(
        self,
        last_err: Exception | None,
        failed: list[str],
        skipped: list[str],
        held: list[str],
        timed_out_now: list[str],
    ) -> HomeAssistantError:
        """
        Return the error for a call no member answered.

        `EmbeddingsTimedOutError` when a timeout, this call's or a recent
        one's, kept a member out, no member failed another way, and none is
        held until its build is checked: that one stays unavailable (#857).
        """
        # This call's timeouts count however long the call took: a hold can
        # run out before a chain of timeouts ends.
        timed_out = timed_out_now + [p for p in skipped if self._timed_out(p)]
        if timed_out and not held and not failed:
            # Held from the end of the call: in a longer chain the first
            # member's hold would run out before the last one timed out.
            until = monotonic() + EMBEDDING_TIMEOUT_HOLD_S
            for provider_id in timed_out_now:
                self._timed_out_until[provider_id] = until
            msg = (
                "No embedding provider answered in time: "
                + ", ".join(timed_out)
                + f" timed out within the last {EMBEDDING_TIMEOUT_HOLD_S:.0f} s"
            )
            return EmbeddingsTimedOutError(msg)
        breaker_skipped = [p for p in skipped if p not in timed_out]
        if last_err is None and timed_out:
            # Skipped after a recent timeout: that is the last error.
            last_err = TimeoutError(
                ", ".join(timed_out)
                + f" timed out within the last {EMBEDDING_TIMEOUT_HOLD_S:.0f} s"
            )
        return self._chain_error(last_err, breaker_skipped, held)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Raise: synchronous embedding is not supported in async HA context."""
        msg = "Use aembed_documents in async context"
        raise NotImplementedError(msg)

    def embed_query(self, text: str) -> list[float]:
        """Raise: synchronous embedding is not supported in async HA context."""
        msg = "Use aembed_query in async context"
        raise NotImplementedError(msg)
