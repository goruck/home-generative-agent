"""Utility functions for Home Generative Agent integration."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import ipaddress
import json
import logging
import re
import secrets
import time
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import parse_qs, urljoin, urlparse, urlsplit, urlunsplit

import httpx
import psycopg
from homeassistant.core import HomeAssistant
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.httpx_client import get_async_client
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from ..const import (  # noqa: TID252
    ANTHROPIC_DEFAULT_MAX_TOKENS,
    ANTHROPIC_THINKING_MAX_BUDGET,
    ANTHROPIC_THINKING_MIN_BUDGET,
    ANTHROPIC_THINKING_RESPONSE_TOKENS,
    CONF_OLLAMA_URL,
    EMBEDDING_MODEL_DIMS,
    FORMER_OLLAMA_MODELS,
    GEMINI_3_RECOMMENDED_TEMPERATURE,
    GEMINI_AUTO_ROUTED_MODELS,
    HTTP_STATUS_BAD_REQUEST,
    HTTP_STATUS_FORBIDDEN,
    HTTP_STATUS_METHOD_NOT_ALLOWED,
    HTTP_STATUS_NOT_IMPLEMENTED,
    HTTP_STATUS_UNAUTHORIZED,
    HTTP_STATUS_WEBPAGE_NOT_FOUND,
    MODEL_CATEGORY_SPECS,
    OLLAMA_BOOL_HINT_TAGS,
    OLLAMA_CATEGORY_URL_KEYS,
    OLLAMA_GPT_EFFORT,
    OLLAMA_OSS_TAG,
    OPENAI_CHAT_COMPLETIONS_PATH,
    RECOMMENDED_OLLAMA_URL,
    SIGNAL_TOOL_INDEX_UPDATED,
)
from .anthropic_client import (
    model_can_turn_thinking_off,
    model_is_adaptive_only,
    thinking_off_configurable,
)
from .db_utils import db_client_keepalives
from .face_api import face_api_request, face_api_url
from .fallback import (
    ainvoke_dropping_unsupported_params,
    echoes_request_headers,
    invoke_dropping_unsupported_params,
    with_member_configurable,
)
from .provider_stall import (
    PROBE_GATE_CLOSED,
    StallProbeDeferredError,
    model_call_budget,
)

if TYPE_CHECKING:
    from collections.abc import (
        AsyncIterator,
        Awaitable,
        Callable,
        Collection,
        Coroutine,
        Iterable,
        Mapping,
        MutableMapping,
        Sequence,
    )

    from homeassistant.core import HomeAssistant

    from .http_types import HAResponse


LOGGER = logging.getLogger(__name__)


_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)
# Reasoning that ends in a </think> with no <think> before it. Qwen3 chat
# templates put the opening tag in the prompt, so the model's own output is the
# reasoning, a bare </think>, then the answer (#1017).
_ORPHAN_THINK = re.compile(r"\A(?:(?!<think>).)*?</think>", re.IGNORECASE | re.DOTALL)

# The last whitespace character of a string: the word boundary extract_final
# truncates on. A plain rfind(" ") misses it when newlines are preserved.
_LAST_WHITESPACE = re.compile(r"\s(?=\S*\Z)")

# Trailing whitespace and dangling punctuation left by a max_chars cut. A
# plain rstrip(" ,;") leaves a newline or tab behind when whitespace is
# preserved, and cannot strip a space that sits behind a comma.
_TRAILING_PUNCT_OR_SPACE = re.compile(r"[\s,;]+\Z")

# ---------------------------
# Exceptions
# ---------------------------


class CannotConnectError(Exception):
    """Network/resource unreachable or bad response."""


class InvalidAuthError(Exception):
    """Credentials present but rejected."""


# ---------------------------
# Helpers
# ---------------------------


def dispatch_on_loop(hass: HomeAssistant, signal: str, *args: Any) -> None:
    """Thread-safe dispatcher send; always run on HA's loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:  # not in any loop
        loop = None
    if loop is hass.loop:
        async_dispatcher_send(hass, signal, *args)
    else:
        hass.loop.call_soon_threadsafe(async_dispatcher_send, hass, signal, *args)


def ensure_http_url(url: str) -> str:
    """Ensure a URL has an explicit scheme."""
    if url.startswith(("http://", "https://")):
        return url
    return f"http://{url}"


def normalized_ollama_url(value: Any) -> str | None:
    """
    Return an Ollama URL in the one form setup keys clients by, or None.

    Every URL setup checks, builds and looks up goes through here, so one server
    written with and without a trailing slash is one server, not two.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return ensure_http_url(text).rstrip("/")


_OLLAMA_PROVIDER_URL_KEYS = ("base_url", "chat_url", "vlm_url", "summarization_url")


def ollama_provider_settings_url(settings: Mapping[str, Any]) -> str:
    """
    Return the Ollama URL a provider's models use, as setup keys it.

    Legacy providers may carry only a per-category URL; one with none uses
    the recommended default, like setup does.
    """
    for key in _OLLAMA_PROVIDER_URL_KEYS:
        if url := normalized_ollama_url(settings.get(key)):
            return url
    return RECOMMENDED_OLLAMA_URL


def normalize_openai_compatible_base_url(url: str) -> str:
    """
    Return an OpenAI-compatible base URL that ends with /v1.

    The OpenAI SDK appends bare paths (/chat/completions, /embeddings) to the
    base URL, and servers such as llama.cpp only guarantee OpenAI-format
    responses under the /v1 prefix — its bare /embeddings route returns a raw
    JSON list that crashes the SDK parser. Accepts URLs entered with or
    without a trailing /v1.
    """
    base = ensure_http_url(url.strip()).rstrip("/")
    if base.endswith("/v1"):
        return base
    return f"{base}/v1"


def ollama_url_for_category(
    options: Mapping[str, Any],
    category: str,
    *,
    fallback: str | None = None,
) -> str | None:
    """Pick the Ollama URL for a model category, falling back to the global URL."""
    specific_key = OLLAMA_CATEGORY_URL_KEYS.get(category)
    if specific_key:
        url = normalized_ollama_url(options.get(specific_key))
        if url:
            return url

    if fallback:
        return normalized_ollama_url(fallback)

    return normalized_ollama_url(options.get(CONF_OLLAMA_URL))


def configured_ollama_urls(
    options: Mapping[str, Any], *, fallback: str | None = None
) -> list[str]:
    """Return a de-duplicated list of configured Ollama URLs."""
    urls: list[str] = []

    base_url = normalized_ollama_url(
        options.get(CONF_OLLAMA_URL)
    ) or normalized_ollama_url(fallback)
    if base_url:
        urls.append(base_url)

    for cat in OLLAMA_CATEGORY_URL_KEYS:
        url = ollama_url_for_category(options, cat, fallback=base_url)
        if url:
            urls.append(url)

    seen: set[str] = set()
    deduped = []
    for url in urls:
        if url in seen:
            continue
        seen.add(url)
        deduped.append(url)
    return deduped


# ---------------------------------------------------------------------------
# Deployment-aware admission control
# ---------------------------------------------------------------------------
# Priority order (highest to lowest):
#   1. Chat (edge)      — marks the full turn active via local_chat_session.
#                         Cancels in-flight Sentinel LLM tasks on entry.
#   2. Video (edge)     — marks video model calls active via local_video_session.
#                         Defers Sentinel LLM tasks for the entire duration:
#                         chat-wait + semaphore-wait + model-call.  This is
#                         intentional — video reserves its slot from entry so
#                         Sentinel cannot interleave with a pending video turn.
#   3. Sentinel (edge)  — calls sentinel_admission before every LLM invocation;
#                         defers if chat OR video is active.
#   Cloud providers     — bypass all local gates.
#   model_provider_uncontended — a local server with capacity to spare: the
#                         chat session, Sentinel admission and its grace, and
#                         the probe gate read the flag set at setup; the video
#                         analyzer reads the option itself before it enters
#                         local_video_session.
# ---------------------------------------------------------------------------

# CONF_MODEL_PROVIDER_UNCONTENDED, as set by the last config-entry setup.
_uncontended: bool = False
# Whether Sentinel's model chain reaches no server a chat, camera,
# summarization or embedding model can reach (#877), as set by the last config-entry
# setup: then no chat or video work can contend with it, and none of the
# gates hold it back.
_sentinel_isolated: bool = False
# Bumped by every config-entry setup: a chat or video session that entered
# before a reload must not touch the counters the reload reset.
_gate_generation: int = 0

_chat_idle = asyncio.Event()
_chat_idle.set()  # "no chat active" by default
_chat_active_count: int = 0
# When the last chat turn ended (monotonic); 0.0 when none has.
_chat_last_end: float = 0.0

_video_idle = asyncio.Event()
_video_idle.set()  # "no video active" by default
_video_active_count: int = 0

_sentinel_last_run: float = 0.0  # monotonic timestamp of last admitted run
# The current deferral streak: when it began, and the last deferral in it. A
# deferral more than a grace after the previous one starts a new streak (#866).
_sentinel_last_defer: float = 0.0
# When the last Sentinel model call ended, whatever its kind (triage,
# explanation, discovery): the gap between calls is measured from it (#866).
_sentinel_last_call_end: float = 0.0
_sentinel_first_defer: float = 0.0
_sentinel_defer_count: int = 0
_sentinel_admissions_deferred_chat: int = 0
_sentinel_admissions_deferred_video: int = 0
_SENTINEL_STARVATION_WARN_S: float = 300.0
_SENTINEL_CANCEL_WAIT_S: float = 2.0
_sentinel_llm_tasks: set[asyncio.Future[Any]] = set()

# Public constant: maximum seconds a Sentinel LLM call waits for chat or video
# to become idle before deferring.  All callers (triage, discovery, explain)
# use the same value so policy changes need only one edit.
SENTINEL_ADMISSION_TIMEOUT_S: float = 2.0
# Seconds after a chat turn ends during which no Sentinel LLM call starts on
# an edge deployment (#866). A voice conversation is several turns with short
# gaps between them; a Sentinel call started in a gap is cancelled by the next
# turn, and on Ollama a cancelled request can wedge the runner, stalling the
# turn that cancelled it. Deferring through the gap keeps Sentinel off the
# GPU until the conversation is over.
SENTINEL_CHAT_GRACE_S: float = 30.0


class SentinelLLMDeferredError(Exception):
    """Raised when a background Sentinel LLM call is deferred or interrupted."""

    def __init__(self, category: str, reason: str, *, started: bool = False) -> None:
        """
        Initialize with the Sentinel LLM category and deferral reason.

        *started* is True when the call had reached the model before chat
        interrupted it, False when admission refused it before any request.
        """
        super().__init__(f"Sentinel {category} {reason}.")
        self.started = started


def is_edge_deployment(deployment: str | None) -> bool:
    """Return True for edge (local) deployments subject to resource gating."""
    return deployment == "edge"


def set_model_provider_uncontended(value: bool) -> None:  # noqa: FBT001
    """Record whether the local gates are bypassed (``model_provider_uncontended``)."""
    global _uncontended  # noqa: PLW0603
    _uncontended = value


_LOOPBACK = "localhost"


def gate_server_for_url(url: object) -> str | None:
    """
    Return the server a local model URL runs on, for the GPU gates (#877).

    The host name, lower-cased; IP literals in canonical form, and every
    loopback or unspecified address as ``localhost``. Ports are ignored: two
    Ollama instances on one machine are taken to share its GPU. None when the
    URL names no host: a server not known.
    """
    text = url.strip() if isinstance(url, str) else ""
    if text and "://" not in text:
        text = f"http://{text}"
    try:
        host = (urlsplit(text).hostname or "").lower().rstrip(".")
    except ValueError:
        host = ""
    if not host or host == _LOOPBACK:
        return host or None
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    if address.is_loopback or address.is_unspecified:
        return _LOOPBACK
    return str(address)


def servers_isolated(
    sentinel: Collection[str | None], foreground: Collection[str | None]
) -> bool:
    """
    Return True when no server in *sentinel* can be one in *foreground* (#877).

    *sentinel* holds the local servers Sentinel's model chain can reach;
    *foreground* those the chat, camera, summarization and embedding chains
    can reach,
    fallbacks included. A server not known (None) may be any server, and an
    empty *sentinel* is not known either.
    """
    if not sentinel or None in sentinel or None in foreground:
        return False
    return not set(sentinel) & set(foreground)


def set_sentinel_isolated(value: bool) -> None:  # noqa: FBT001
    """Record whether Sentinel's model has servers of its own (#877)."""
    global _sentinel_isolated  # noqa: PLW0603
    _sentinel_isolated = value


def _gated(deployment: str | None) -> bool:
    """Return True when calls on *deployment* go through the local gates."""
    return is_edge_deployment(deployment) and not _uncontended


def sentinel_calls_gated(deployment: str | None) -> bool:
    """
    Return True when Sentinel calls on *deployment* share a local GPU (#866).

    Such calls yield to chat and video (admission, the chat grace,
    cancellation by chat) and are limited per run and spaced by a gap. A
    cloud provider, a local server marked ``model_provider_uncontended``, or
    a Sentinel model on servers no foreground model can reach (#877) is not.
    """
    return _gated(deployment) and not _sentinel_isolated


@contextlib.asynccontextmanager
async def local_chat_session(
    deployment: str, *, category: str = "chat"
) -> AsyncIterator[None]:
    """
    Mark a local chat turn active for its full duration.

    Clears _chat_idle for the entire turn so Sentinel LLM invocations can
    check for active chat and defer.  No-op for cloud deployments and when
    ``model_provider_uncontended`` is set.
    The try/finally guarantees the counter resets on cancellation or exception.
    """
    if not _gated(deployment):
        yield
        return
    global _chat_active_count, _chat_last_end  # noqa: PLW0603
    generation = _gate_generation
    _chat_active_count += 1
    _chat_idle.clear()
    try:
        await _cancel_active_sentinel_llm_tasks(category)
        LOGGER.debug(
            "Local chat resource gate active (configured_deployment=%s, category=%s).",
            deployment,
            category,
        )
        yield
    finally:
        _chat_last_end = time.monotonic()
        # A turn that entered before a reload is not in the count the reload
        # reset: its exit must neither go below zero nor open the gate under
        # a turn that entered after the reload.
        if generation == _gate_generation:
            _chat_active_count = max(0, _chat_active_count - 1)
            if _chat_active_count == 0:
                _chat_idle.set()
        LOGGER.debug(
            "Local chat resource gate ended (configured_deployment=%s, category=%s).",
            deployment,
            category,
        )


@contextlib.asynccontextmanager
async def local_video_session(deployment: str) -> AsyncIterator[None]:
    """
    Mark a local video model call active for its duration.

    Clears _video_idle so Sentinel admission can detect and defer.
    Reference-counted: deferral lifts only when the last concurrent video
    context exits.  No-op for cloud deployments and when
    ``model_provider_uncontended`` is set.
    The try/finally guarantees the flag resets on cancellation or exception.
    """
    if not _gated(deployment):
        yield
        return
    global _video_active_count  # noqa: PLW0603
    generation = _gate_generation
    _video_active_count += 1
    _video_idle.clear()
    try:
        LOGGER.debug("Video session active (deployment=%s).", deployment)
        yield
    finally:
        if generation == _gate_generation:
            _video_active_count = max(0, _video_active_count - 1)
            if _video_active_count == 0:
                _video_idle.set()
        LOGGER.debug("Video session ended (deployment=%s).", deployment)


def video_is_active() -> bool:
    """Return True if any video model call is currently in progress."""
    return not _video_idle.is_set()


def foreground_is_active() -> bool:
    """Return True while a chat turn or a video model call holds the GPU."""
    return not _chat_idle.is_set() or not _video_idle.is_set()


def sentinel_call_gap_remaining_s(gap_s: float) -> float:
    """Return how long to wait so that *gap_s* passes between Sentinel model calls."""
    if _sentinel_last_call_end <= 0.0 or gap_s <= 0.0:
        return 0.0
    return max(0.0, gap_s - (time.monotonic() - _sentinel_last_call_end))


def _note_sentinel_call_end() -> None:
    global _sentinel_last_call_end  # noqa: PLW0603
    _sentinel_last_call_end = time.monotonic()


async def wait_sentinel_call_gap(gap_s: float, deployment: str | None) -> None:
    """
    Wait until *gap_s* has passed since the last Sentinel model call (#866).

    Only on a gated deployment. Re-checked once after the sleep: a discovery
    call ending during the sleep moves the clock.
    """
    if not sentinel_calls_gated(deployment):
        return
    if (gap_left := sentinel_call_gap_remaining_s(gap_s)) > 0.0:
        await asyncio.sleep(gap_left)
    if (gap_left := sentinel_call_gap_remaining_s(gap_s)) > 0.0:
        await asyncio.sleep(gap_left)


def chat_grace_remaining_s() -> float:
    """Return how long the grace period after the last chat turn still runs."""
    if _chat_last_end <= 0.0:
        return 0.0
    return max(0.0, SENTINEL_CHAT_GRACE_S - (time.monotonic() - _chat_last_end))


def make_gated_probe_runner(
    deployment_of: Callable[[str], str | None],
    isolated_of: Callable[[str], bool] | None = None,
) -> Callable[[str, Callable[[], Awaitable[Any]]], Awaitable[Any]]:
    """
    Return the ``run_probe`` callable for ``ProviderStallTracker`` (#866).

    A probe to a provider on a gated deployment (edge, and not
    ``model_provider_uncontended``) is skipped while a chat turn or video
    call holds the GPU, with ``StallProbeDeferredError`` so the tracker tries
    again soon. The chat grace does not apply: a stalled chat provider's
    turns fail at once, so a user retrying it would otherwise hold its probe
    off for good. Once sent, the probe is not cancelled for chat or video
    (it is not a tracked Sentinel task): cancelling a request on a runner
    that just recovered can wedge it again. Cloud and uncontended providers
    are probed directly, and so is a provider *isolated_of* says no chat,
    camera, summarization or embedding model can reach (#877).
    """

    async def _run_probe(provider_id: str, probe: Callable[[], Awaitable[Any]]) -> Any:
        if (
            _gated(deployment_of(provider_id))
            and not (isolated_of is not None and isolated_of(provider_id))
            and foreground_is_active()
        ):
            raise StallProbeDeferredError(PROBE_GATE_CLOSED)
        return await probe()

    return _run_probe


async def wait_for_chat_idle(timeout_s: float) -> bool:
    """Wait for chat to become idle. Returns True when idle, False on timeout."""
    if _chat_idle.is_set():
        return True
    try:
        async with asyncio.timeout(timeout_s):
            await _chat_idle.wait()
    except TimeoutError:
        return False
    else:
        return True


async def _cancel_active_sentinel_llm_tasks(category: str) -> None:
    """Cancel in-flight Sentinel LLM HTTP calls before foreground chat proceeds."""
    tasks = [task for task in _sentinel_llm_tasks if not task.done()]
    if not tasks:
        return
    LOGGER.warning(
        "Cancelling %d active Sentinel LLM call(s) for foreground %s.",
        len(tasks),
        category,
    )
    for task in tasks:
        task.cancel()
    try:
        await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True),
            timeout=_SENTINEL_CANCEL_WAIT_S,
        )
    except TimeoutError:
        LOGGER.warning(
            "Sentinel LLM task(s) did not cancel within %.1fs; "
            "GPU contention may persist briefly.",
            _SENTINEL_CANCEL_WAIT_S,
        )


def cancel_requested() -> bool:
    """
    Return True when the calling task itself is being cancelled.

    Only a chat turn cancelling the Sentinel call is a deferral: a reload or
    shutdown cancelling the caller must reach it as a cancellation, or the
    engine's stop() sees a deferral and returns before it unsubscribes.

    It also catches a cancel that never arrived as one. Cancelling a task
    that awaits another task cancels the inner one; if that inner work (a
    provider SDK, a database driver) turns the cancel into an ordinary error
    or returns anyway, the caller gets that result, but this stays True. A
    broad ``except Exception`` on such a path must re-raise when it is True,
    or a Sentinel run carries on through a shutdown (#985).
    """
    current = asyncio.current_task()
    return current is not None and current.cancelling() > 0


# How long one cancellation gets to land, and how many are sent, before a
# stop or an unload stops waiting on a task (see cancel_and_wait).
CANCEL_WAIT_S = 2.0
CANCEL_ATTEMPTS = 5


def _note_task_error(task: asyncio.Task[Any], what: str) -> None:
    """
    Log the error a finished task ended with, if any, and mark it read.

    ``asyncio.wait`` does not read it, so a loop that died would otherwise
    print "Task exception was never retrieved" during the restart.
    """
    if task.cancelled():
        return
    err = task.exception()
    if err is not None:
        LOGGER.warning("The %s had stopped with an error.", what, exc_info=err)


async def cancel_and_wait(
    task: object,
    what: str,
    *,
    wait_s: float | None = None,
    attempts: int | None = None,
) -> None:
    """
    Cancel *task* and wait for it to finish; a no-op for None or a done task.

    *what* names the task in the give-up warning: a task we do not own (the
    store worker) carries only an auto-generated name. *wait_s* and
    *attempts* default to ``CANCEL_WAIT_S`` and ``CANCEL_ATTEMPTS``, read at
    call time.

    ``asyncio.wait`` rather than ``await task``: the latter would raise the
    task's CancelledError here, and suppressing it would also swallow a
    cancellation of the caller itself (Home Assistant shutdown, a reload
    cancelled), which must keep propagating. A task that failed with an
    error is not re-raised here either, so the caller's cleanup still runs.

    The wait is bounded and the cancel repeated, because one cancel is not
    guaranteed to end a task we do not own: langgraph's batch worker catches
    any ordinary exception out of the in-flight batch (handing it to callers
    still waiting, if any) and goes back to its queue, so a cancel that the
    database driver turns into such an exception leaves the worker alive.
    Waiting on it without a timeout held the entry in UNLOAD_IN_PROGRESS for
    good, taking every entity with it. A Sentinel run that caught its cancel
    held Home Assistant's shutdown the same way (#985). A repeated cancel
    ends a task at its next await; one that is absorbed again gets another,
    hence several attempts. A task that outlives them all is logged and left
    behind rather than allowed to block the caller.
    """
    if not isinstance(task, asyncio.Task):
        return
    if task.done():
        _note_task_error(task, what)
        return
    wait_s = CANCEL_WAIT_S if wait_s is None else wait_s
    attempts = CANCEL_ATTEMPTS if attempts is None else attempts
    for _ in range(attempts):
        task.cancel()
        done, _pending = await asyncio.wait([task], timeout=wait_s)
        if done:
            _note_task_error(task, what)
            return
    LOGGER.warning(
        "The %s (%s) did not stop after %d cancellations; continuing without "
        "it. It may keep a database connection or a model call open.",
        what,
        task.get_name(),
        attempts,
    )


def _record_admission(health_stats: MutableMapping[str, Any] | None) -> None:
    """Note an admitted Sentinel call: the starvation clock and stats reset."""
    global _sentinel_first_defer, _sentinel_last_defer  # noqa: PLW0603
    global _sentinel_last_run, _sentinel_defer_count  # noqa: PLW0603
    _sentinel_last_run = time.monotonic()
    _sentinel_first_defer = 0.0
    _sentinel_last_defer = 0.0
    _sentinel_defer_count = 0
    if health_stats is not None:
        health_stats["sentinel_admission_degraded"] = False
        health_stats["sentinel_admission_degraded_category"] = None
        health_stats["sentinel_admission_consecutive_deferrals"] = 0
        health_stats["sentinel_admission_starved_for_s"] = 0


async def sentinel_admission(
    deployment: str,
    *,
    category: str,
    timeout_s: float,
    health_stats: MutableMapping[str, Any] | None = None,
) -> bool:
    """
    Return True if a Sentinel LLM call may proceed.

    Edge: returns False at once while a chat turn is active or ended less
    than ``SENTINEL_CHAT_GRACE_S`` ago (a chat turn can only end into that
    grace, so waiting for it would never admit the call, #866); otherwise
    waits up to timeout_s for video to become idle and returns False if it
    is still active, so the caller can defer the pass. A grace deferral
    counts as a chat deferral. The grace yields once Sentinel has been
    deferred for the degraded threshold in a row, so chat turns arriving
    every few seconds cannot hold Sentinel off for good.
    Cloud, ``model_provider_uncontended``, and a Sentinel model on servers of
    its own (#877): always admitted; "Edge" above is a shared local server.
    Tracks last-admitted timestamp and consecutive deferral count for health
    monitoring; logs a WARNING when Sentinel has been starved beyond the
    starvation threshold.
    """
    global _sentinel_first_defer, _sentinel_last_defer, _sentinel_defer_count  # noqa: PLW0603
    global _sentinel_admissions_deferred_chat, _sentinel_admissions_deferred_video  # noqa: PLW0603
    if not sentinel_calls_gated(deployment):
        _record_admission(health_stats)
        return True

    deferred = not _chat_idle.is_set()
    # A chat turn that just ended is likely followed by another (#866): defer
    # at once rather than start a call its next turn would cancel. Unless
    # Sentinel has been deferred for the degraded threshold in a row: then
    # the grace yields, or chat turns every few seconds would hold it off
    # for good. The streak is deferrals no more than a grace apart, not the
    # time since the last admitted call or since some earlier deferral: a
    # quiet house has nothing to admit for hours, and that is not starvation.
    if not deferred and (grace_left := chat_grace_remaining_s()) > 0.0:
        now = time.monotonic()
        streak_alive = (
            _sentinel_first_defer > 0.0
            and now - _sentinel_last_defer <= SENTINEL_CHAT_GRACE_S
        )
        deferred_for_s = now - _sentinel_first_defer if streak_alive else 0.0
        if deferred_for_s > _SENTINEL_STARVATION_WARN_S:
            # At most once per threshold: the admission resets the streak.
            LOGGER.warning(
                "Sentinel %s admitted inside the chat grace after %.0fs of "
                "deferrals in a row: chat turns are arriving too often for the "
                "grace to hold, so this call can be cancelled by the next one.",
                category,
                deferred_for_s,
            )
        else:
            LOGGER.debug(
                "Sentinel %s deferred: a chat turn ended %.0fs ago (grace %.0fs).",
                category,
                SENTINEL_CHAT_GRACE_S - grace_left,
                SENTINEL_CHAT_GRACE_S,
            )
            deferred = True
    if not deferred:
        try:
            async with asyncio.timeout(timeout_s):
                await _video_idle.wait()
        except TimeoutError:
            deferred = True
        # A chat turn that started during the video wait holds the GPU too.
        deferred = deferred or not _chat_idle.is_set()
    if deferred:
        # Attribute the deferral: chat (active or in its grace) or video.
        chat_blocking = not _chat_idle.is_set() or chat_grace_remaining_s() > 0.0
        video_blocking = not _video_idle.is_set()
        _sentinel_defer_count += 1
        if chat_blocking:
            _sentinel_admissions_deferred_chat += 1
        if video_blocking:
            _sentinel_admissions_deferred_video += 1
        now = time.monotonic()
        if (
            _sentinel_first_defer <= 0
            or now - _sentinel_last_defer > SENTINEL_CHAT_GRACE_S
        ):
            _sentinel_first_defer = now  # a new streak
        _sentinel_last_defer = now
        last_activity = _sentinel_last_run or _sentinel_first_defer
        starved_for_s = now - last_activity
        degraded = starved_for_s > _SENTINEL_STARVATION_WARN_S
        if health_stats is not None:
            health_stats["sentinel_admission_degraded"] = degraded
            health_stats["sentinel_admission_degraded_category"] = (
                category if degraded else None
            )
            health_stats["sentinel_admission_consecutive_deferrals"] = (
                _sentinel_defer_count
            )
            health_stats["sentinel_admission_starved_for_s"] = int(starved_for_s)
        if degraded:
            LOGGER.warning(
                "Sentinel %s deferred %d consecutive time(s); "
                "last successful run or first deferral %.0fs ago. "
                "Consider reducing chat load or tuning sentinel intervals.",
                category,
                _sentinel_defer_count,
                starved_for_s,
            )
        return False
    _record_admission(health_stats)
    return True


def sentinel_admission_counters() -> dict[str, int]:
    """Return and reset Sentinel admission deferral counters since last call."""
    global _sentinel_admissions_deferred_chat, _sentinel_admissions_deferred_video  # noqa: PLW0603
    result = {
        "deferred_chat": _sentinel_admissions_deferred_chat,
        "deferred_video": _sentinel_admissions_deferred_video,
    }
    _sentinel_admissions_deferred_chat = 0
    _sentinel_admissions_deferred_video = 0
    return result


async def run_sentinel_llm_call(  # noqa: PLR0913
    call_factory: Callable[[], Coroutine[Any, Any, Any]],
    *,
    deployment: str,
    category: str,
    admission_timeout_s: float,
    call_timeout_s: float,
    health_stats: MutableMapping[str, Any] | None = None,
) -> Any:
    """Run a Sentinel LLM call with chat-priority admission and interruption."""
    if not await sentinel_admission(
        deployment,
        category=category,
        timeout_s=admission_timeout_s,
        health_stats=health_stats,
    ):
        raise SentinelLLMDeferredError(
            category, "deferred; chat, its grace or video holds the model"
        )

    # The task copies the budget, so a fallback chain inside it can split the
    # time between providers (#828).
    with model_call_budget(call_timeout_s):
        task = asyncio.create_task(call_factory())
    # Only a call on the shared local GPU yields to chat: a cloud Sentinel
    # model beside a local chat model is not in its way (#866).
    if sentinel_calls_gated(deployment):
        _sentinel_llm_tasks.add(task)
    return await _await_sentinel_call(task, category, call_timeout_s)


async def _await_sentinel_call(
    task: asyncio.Task[Any], category: str, call_timeout_s: float
) -> Any:
    """
    Await a Sentinel model-call task; a cancel of the caller always wins.

    Cancelling the caller cancels *task*. If the provider library inside it
    turns that cancel into an ordinary error, or returns anyway, the caller
    must still see a cancellation (#985): triage would otherwise fail open
    on the error and the Sentinel run go on through a shutdown.
    """
    try:
        result = await asyncio.wait_for(task, timeout=call_timeout_s)
    except asyncio.CancelledError as err:
        if cancel_requested():
            raise
        raise SentinelLLMDeferredError(
            category, "interrupted by foreground chat", started=True
        ) from err
    except Exception as err:
        if cancel_requested():
            # Never chain an error that may carry an echoed API key (h11).
            raise asyncio.CancelledError from (
                None if echoes_request_headers(err) else err
            )
        raise
    finally:
        _sentinel_llm_tasks.discard(task)
        _note_sentinel_call_end()
    if cancel_requested():
        raise asyncio.CancelledError
    return result


async def run_sentinel_llm_call_in_executor(  # noqa: PLR0913
    call_factory: Callable[[], Any],
    *,
    deployment: str,
    category: str,
    admission_timeout_s: float,
    call_timeout_s: float,
    health_stats: MutableMapping[str, Any] | None = None,
) -> Any:
    """Run a blocking Sentinel LLM call off the event loop."""
    if not await sentinel_admission(
        deployment,
        category=category,
        timeout_s=admission_timeout_s,
        health_stats=health_stats,
    ):
        raise SentinelLLMDeferredError(
            category, "deferred; chat, its grace or video holds the model"
        )

    task = asyncio.create_task(asyncio.to_thread(call_factory))
    if sentinel_calls_gated(deployment):
        _sentinel_llm_tasks.add(task)
    return await _await_sentinel_call(task, category, call_timeout_s)


# Ollama models already warned about reasoning although reasoning is off,
# keyed by (model, what was seen): each is logged once per setup of the entry
# (async_setup_entry clears both), so a fix can be checked after a reload.
_REASONING_DESPITE_OFF_WARNED: set[tuple[str, str]] = set()
# Per Ollama model with reasoning off: timeouts since its last reply, and when
# the last counted one happened (monotonic). Any reply resets it.
_REASONING_OFF_TIMEOUTS: dict[str, tuple[int, float]] = {}
# A single timeout is often a cold load or a busy GPU, not a model that
# reasons anyway; the warning waits for this many.
_REASONING_OFF_TIMEOUTS_BEFORE_WARNING = 3
# Calls abandoned on a timeout keep running at the server, so the next calls
# of the same run queue behind them and time out too: timeouts this close to
# the last counted one are one slow moment, not more evidence.
_REASONING_OFF_TIMEOUT_SPACING_S = 300.0
# Reasoning text, not just the tags: a model that honors "off" may still
# write an empty <think></think>.
_THINK_TEXT = re.compile(
    r"<think>\s*(?!</think>)\S.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL
)
_ORPHAN_THINK_TEXT = re.compile(
    r"\A\s*(?!</think>)(?:(?!<think>)\S)(?:(?!<think>).)*?</think>",
    re.IGNORECASE | re.DOTALL,
)

_REASONING_OFF_FIX = (
    "Choose another model for Sentinel (the Sentinel Model, or the "
    "Conversation model while Sentinel runs on it), or pull this model's "
    "tag again."
)


def _reasoning_off_ollama_members(model: Any) -> tuple[set[str], int]:
    """
    Return the Ollama model names bound with reasoning off, and the chain size.

    ``reasoning_field`` sets ``reasoning: False`` only for an Ollama model
    that can think, so a member's bound config says both the provider and the
    setting. A ``FallbackChatModel`` (which wraps even a single provider) is
    looked through to its members.
    """
    chain = getattr(model, "chain", None)
    members = [member for member, *_ in chain] if isinstance(chain, list) else []
    names: set[str] = set()
    ambiguous: set[str] = set()
    for candidate in members or [model]:
        config = getattr(candidate, "config", None)
        configurable = config.get("configurable") if isinstance(config, dict) else None
        if not isinstance(configurable, dict) or not configurable.get("model"):
            continue
        name = str(configurable["model"])
        if configurable.get("reasoning") is False:
            names.add(name)
        else:
            # The same tag with reasoning on elsewhere in the chain: a reply
            # naming it cannot say which member wrote it.
            ambiguous.add(name)
    return names - ambiguous, max(len(members), 1)


def _warn_reasoning_despite_off_once(name: str, kind: str, message: str) -> None:
    key = (name, kind)
    if key in _REASONING_DESPITE_OFF_WARNED:
        return
    _REASONING_DESPITE_OFF_WARNED.add(key)
    LOGGER.warning(message)


def _note_reasoning_despite_off(
    model: Any, category: str, *, result: Any = None, timed_out: bool = False
) -> None:
    """
    Log once when an Ollama Sentinel model seems to reason with reasoning off.

    Some Ollama builds ignore ``reasoning: False`` and write a <think> block
    into the reply, which makes Sentinel calls slow enough to time out with
    nothing saying why (#1065). The fix is the user's: another model for
    Sentinel, or the model's tag pulled again. A reply is blamed on the model
    that wrote it (``response_metadata``); a timeout only on a chain of one
    model, since a fallback chain does not say which member ran out of time.
    """
    names, size = _reasoning_off_ollama_members(model)
    if not names:
        return
    if timed_out:
        if size != 1:
            return
        (name,) = names
        now = time.monotonic()
        count, last = _REASONING_OFF_TIMEOUTS.get(name, (0, 0.0))
        if count and now - last < _REASONING_OFF_TIMEOUT_SPACING_S:
            return
        count += 1
        _REASONING_OFF_TIMEOUTS[name] = (count, now)
        if count >= _REASONING_OFF_TIMEOUTS_BEFORE_WARNING:
            _warn_reasoning_despite_off_once(
                name,
                "timeout",
                f"Sentinel calls to Ollama model {name} timed out {count} times "
                "since its last reply, with reasoning off. The model may be too "
                "slow, or it may reason anyway, as some Ollama models and builds "
                "do. If it reasons anyway: " + _REASONING_OFF_FIX,
            )
        return
    metadata = getattr(result, "response_metadata", None)
    answered = (
        metadata.get("model") or metadata.get("model_name")
        if isinstance(metadata, dict)
        else None
    )
    if size == 1:
        # One model: the reply is its own, whatever name the server echoes
        # (``qwen3`` may come back as ``qwen3:latest``).
        name = next(iter(names))
    elif answered and str(answered) in names:
        name = str(answered)
    else:
        return
    _REASONING_OFF_TIMEOUTS.pop(name, None)
    content = getattr(result, "content", None)
    if not isinstance(content, str) or not (
        _THINK_TEXT.search(content) or _ORPHAN_THINK_TEXT.search(content)
    ):
        return
    _warn_reasoning_despite_off_once(
        name,
        "think",
        f"Ollama model {name} reasoned in a Sentinel {category} reply although "
        "reasoning is off. This model or build ignores the setting, which "
        "makes Sentinel calls slow and can time them out. " + _REASONING_OFF_FIX,
    )


def reset_reasoning_despite_off_warnings() -> None:
    """Forget the warnings and timeout counts (on entry setup)."""
    _REASONING_DESPITE_OFF_WARNED.clear()
    _REASONING_OFF_TIMEOUTS.clear()


def _sentinel_output_limit_configurable(
    member: Any, _deployment: str, *, output_limit: int
) -> dict[str, Any]:
    """
    Return one model's configurable values with a Sentinel output limit.

    Only an Ollama model with reasoning off, or one that cannot reason, gets
    the limit: its config carries ``num_predict`` (the other providers' do
    not), and ``reasoning_field`` leaves no truthy ``reasoning`` on it. With
    reasoning on, the reasoning counts against ``num_predict``, so a limit
    sized for the answer would end the reply before the answer began. gpt-oss
    is left out for the same reason: it reasons at some effort whatever the
    setting says.
    """
    config = getattr(member, "config", None)
    configurable = config.get("configurable") if isinstance(config, dict) else None
    cfg = dict(configurable) if isinstance(configurable, dict) else {}
    if "num_predict" not in cfg or cfg.get("reasoning"):
        return cfg
    if _guess_ollama_reasoning(str(cfg.get("model") or ""))[1] == OLLAMA_GPT_EFFORT:
        return cfg
    cfg["num_predict"] = output_limit
    return cfg


def with_sentinel_output_limit(
    model: Any, deployment: str, output_limit: int | None
) -> Any:
    """
    Return *model* with a short reply limit for one kind of Sentinel call.

    An Ollama model that reasons although reasoning is off can write
    thousands of tokens before a two-sentence answer, holding the GPU until
    the call times out (#1065). The limit ends such a reply early. It does not
    rescue the answer: a reply cut inside its reasoning is still no answer.
    A model with no bound config (nothing to read the provider from) is
    returned as it is.
    """
    if output_limit is None:
        return model
    if not isinstance(getattr(model, "config", None), dict):
        return model
    return with_member_configurable(
        model,
        partial(_sentinel_output_limit_configurable, output_limit=output_limit),
        deployment,
    )


def reply_cut_at_output_limit(result: Any) -> bool:
    """Return True when a model reply ended because it ran out of output."""
    metadata = getattr(result, "response_metadata", None)
    if not isinstance(metadata, dict):
        return False
    # Ollama, OpenAI and Gemini, then Anthropic.
    reason = (
        metadata.get("done_reason")
        or metadata.get("finish_reason")
        or metadata.get("stop_reason")
    )
    if str(reason).lower() in {"length", "max_tokens"}:
        return True
    # The Responses API reports it as an incomplete status, not a reason.
    incomplete = metadata.get("incomplete_details")
    return (
        metadata.get("status") == "incomplete"
        and isinstance(incomplete, dict)
        and incomplete.get("reason") == "max_output_tokens"
    )


async def run_sentinel_model_call(  # noqa: PLR0913
    model: Any,
    messages: Any,
    *,
    deployment: str,
    category: str,
    admission_timeout_s: float,
    call_timeout_s: float,
    health_stats: MutableMapping[str, Any] | None = None,
    output_limit: int | None = None,
) -> Any:
    """
    Run a Sentinel model call, preferring sync ``invoke`` off the event loop.

    ``output_limit`` caps the reply length of an Ollama model with reasoning
    off (see ``with_sentinel_output_limit``); None leaves it to the server.
    """
    noted_model = model
    model = with_sentinel_output_limit(model, deployment, output_limit)
    invoke = getattr(model, "invoke", None)
    try:
        if callable(invoke):
            result = await run_sentinel_llm_call_in_executor(
                lambda: invoke_dropping_unsupported_params(model, messages),
                deployment=deployment,
                category=category,
                admission_timeout_s=admission_timeout_s,
                call_timeout_s=call_timeout_s,
                health_stats=health_stats,
            )
        else:
            result = await run_sentinel_llm_call(
                lambda: ainvoke_dropping_unsupported_params(model, messages),
                deployment=deployment,
                category=category,
                admission_timeout_s=admission_timeout_s,
                call_timeout_s=call_timeout_s,
                health_stats=health_stats,
            )
    except TimeoutError:
        _note_reasoning_despite_off(noted_model, category, timed_out=True)
        raise
    _note_reasoning_despite_off(noted_model, category, result=result)
    return result


async def generate_embeddings(
    emb: Any,
    texts: Sequence[str],
) -> list[list[float]]:
    """
    Generate embeddings for the given texts.

    Embedding models are expected to be small enough to run concurrently with
    LLM work, so no chat-priority gate is applied regardless of provider.
    For Gemini embeddings, output_dimensionality is forced to EMBEDDING_MODEL_DIMS
    to match the pgvector index.
    """
    texts_list = [t for t in texts if t]
    if not texts_list:
        return []
    if isinstance(emb, GoogleGenerativeAIEmbeddings):
        return await emb.aembed_documents(
            texts_list, output_dimensionality=EMBEDDING_MODEL_DIMS
        )
    return await emb.aembed_documents(texts_list)


# Service-name prefix of a Home Assistant companion-app notify service.
MOBILE_APP_SERVICE_PREFIX = "mobile_app_"


def discover_mobile_notify_service(hass: HomeAssistant) -> str | None:
    """Return the name of a mobile_app notify service if available."""
    # Returns just the service *name* (e.g., "mobile_app_lindos_iphone")
    services = hass.services.async_services().get("notify", {})
    # `services` is a dict mapping service_name -> Service object
    for svc_name in services:
        if svc_name.startswith(MOBILE_APP_SERVICE_PREFIX):
            return svc_name
    return None


def list_mobile_notify_services(hass: HomeAssistant) -> list[str]:
    """Return a sorted list like ['notify.mobile_app_xxx', ...]."""
    services = hass.services.async_services().get("notify", {}) or {}
    return sorted(
        f"notify.{name}"
        for name in services
        if name.startswith(MOBILE_APP_SERVICE_PREFIX)
    )


def default_mobile_notify_service(hass: HomeAssistant) -> str | None:
    """Best default mobile_app notify service name or None."""
    services = list_mobile_notify_services(hass)
    return services[0] if services else None


def hash_pin(pin: str, *, salt: str | None = None) -> tuple[str, str]:
    """Return (hash, salt) for a numeric PIN using PBKDF2-HMAC."""
    if not salt:
        salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", pin.encode("utf-8"), salt.encode("utf-8"), 120_000
    )
    return digest.hex(), salt


def verify_pin(pin: str, *, hashed: str, salt: str) -> bool:
    """Compare a PIN against the stored hash+salt."""
    digest, _ = hash_pin(pin, salt=salt)
    return hmac.compare_digest(digest, hashed)


EXCLUSION_ENTRY_MAX_LEN = 256

# Exclusion entries may only use the entity-ID alphabet (lowercase letters,
# digits, underscore, the domain separator dot) plus the two simple glob
# wildcards. Character classes ("[...]") are rejected outright: their syntax
# characters defeat any "has a literal character" check — e.g. "[!.]*.*"
# reads as having literals but matches every valid entity ID — and no
# realistic entity-ID pattern needs them.
_EXCLUSION_ENTRY_ALLOWED_RE = re.compile(r"[a-z0-9_.*?]+\Z")
_EXCLUSION_ENTRY_LITERAL_RE = re.compile(r"[a-z0-9_]")


def valid_exclusion_entry(entry: str) -> bool:
    """
    Return True when *entry* is a usable sentinel exclusion entry.

    Entries are entity IDs or glob patterns over them (``*`` and ``?`` only).
    Four rules keep a security engine from failing open on a typo: the entry
    must use only the entity-ID alphabet plus ``*``/``?`` (no ``[...]``
    character classes — see the comment above), must contain a dot (entity
    IDs are ``domain.object``), must contain at least one literal
    ``[a-z0-9_]`` character (rejecting match-everything spellings like ``*``
    and ``*.*``), and must fit in ``EXCLUSION_ENTRY_MAX_LEN``. Shared by the
    engine option parser and the config-flow field validator so both stay in
    lockstep.
    """
    if "." not in entry or len(entry) > EXCLUSION_ENTRY_MAX_LEN:
        return False
    if _EXCLUSION_ENTRY_ALLOWED_RE.fullmatch(entry) is None:
        return False
    return _EXCLUSION_ENTRY_LITERAL_RE.search(entry) is not None


# ---------------------------
# Health checks
# ---------------------------


def _http_status(resp: HAResponse) -> str:
    """Name an HTTP error status for a validator's exception message."""
    return f"HTTP {resp.status_code}"


def redact_url(url: str) -> str:
    """Return ``url`` without credentials, query or fragment, for logging."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        # Malformed (bad IPv6 brackets, non-numeric port): nothing safe to show.
        return "<invalid URL>"
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    if port is not None:
        host = f"{host}:{port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


# Transport errors whose text is safe to log: it names the network failure,
# never the request. Other httpx errors can quote it: h11 rejects a key with a
# stray newline as "Illegal header value b'Bearer sk-...'", key included.
_SAFE_CAUSE_TYPES: tuple[type[BaseException], ...] = (
    TimeoutError,
    httpx.TimeoutException,
    httpx.NetworkError,
    OSError,
)


def safe_error_text(err: BaseException) -> str:
    """
    Name an error, with its text only when that cannot quote a request header.

    For logging transport errors raised while a request carried an API key:
    h11 rejects a key with a stray newline and repeats it in its message.
    """
    name = type(err).__name__
    detail = (
        str(err)
        if isinstance(err, _SAFE_CAUSE_TYPES) and not echoes_request_headers(err)
        else ""
    )
    return f"{name}: {detail}" if detail else name


def health_failure_reason(err: Exception) -> str:
    """
    Describe why a health check failed, readably and without secrets.

    The validators raise ``CannotConnectError`` from the transport error, so
    the error itself often has no message, and a ``TimeoutError`` prints as
    nothing at all. Naming the cause's type keeps the log line readable
    (issue #711); its text is added only for error types that cannot carry a
    request header (see ``_SAFE_CAUSE_TYPES``).
    """
    cause = err.__cause__
    if cause is not None:
        return safe_error_text(cause)
    return str(err) or type(err).__name__


async def ollama_healthy(
    hass: HomeAssistant, base_url: str, timeout_s: float = 2.0
) -> bool:
    """Return True if Ollama is reachable, False otherwise."""
    try:
        await validate_ollama_url(hass, base_url, timeout_s)
    except CannotConnectError as err:
        LOGGER.warning(
            "Ollama health check failed (%s): %s",
            redact_url(ensure_http_url(base_url)),
            health_failure_reason(err),
        )
        return False
    else:
        return True


async def openai_healthy(
    hass: HomeAssistant, api_key: str | None, timeout_s: float = 2.0
) -> bool:
    """Return True if OpenAI API is reachable, False otherwise."""
    if not api_key:
        LOGGER.debug("OpenAI health check skipped: not configured.")
        return False
    try:
        await validate_openai_key(hass, api_key, timeout_s)
    except (CannotConnectError, InvalidAuthError) as err:
        LOGGER.warning("OpenAI health check failed: %s", health_failure_reason(err))
        return False
    else:
        return True


async def gemini_healthy(
    hass: HomeAssistant, api_key: str | None, timeout_s: float = 2.0
) -> bool:
    """Return True if Gemini API is reachable, False otherwise."""
    if not api_key:
        LOGGER.debug("Gemini health check skipped: not configured.")
        return False
    try:
        await validate_gemini_key(hass, api_key, timeout_s)
    except (CannotConnectError, InvalidAuthError) as err:
        LOGGER.warning("Gemini health check failed: %s", health_failure_reason(err))
        return False
    else:
        return True


# ---------------------------
# Validators
# ---------------------------


async def validate_ollama_url(
    hass: HomeAssistant, base_url: str, timeout_s: float = 10.0
) -> None:
    """Validate that the Ollama endpoint is reachable."""
    if not base_url:
        return
    base_url = ensure_http_url(base_url)
    client = get_async_client(hass)
    try:
        async with asyncio.timeout(timeout_s):
            resp = await client.get(urljoin(base_url.rstrip("/") + "/", "api/tags"))
    except (TimeoutError, httpx.RequestError) as err:
        LOGGER.debug("Ollama connectivity exception: %s", safe_error_text(err))
        raise CannotConnectError from err
    except (httpx.InvalidURL, ValueError) as err:
        # A malformed saved URL must fail its check, not abort setup.
        raise CannotConnectError(type(err).__name__) from err
    else:
        if resp.status_code >= HTTP_STATUS_BAD_REQUEST:
            raise CannotConnectError(_http_status(resp))


async def _ollama_json(
    hass: HomeAssistant,
    base_url: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any] | None:
    """
    Return an Ollama API reply as a dict, or None if there is no usable one.

    GETs ``path``, or POSTs ``body`` when one is given. None covers an empty
    or malformed URL, an unreachable server, an HTTP error and a reply that
    is not a JSON object, so callers can treat every one as "can't tell".
    """
    if not base_url:
        return None
    client = get_async_client(hass)
    try:
        # Inside the try: a malformed saved URL raises ValueError here.
        url = urljoin(ensure_http_url(base_url).rstrip("/") + "/", path)
        async with asyncio.timeout(timeout_s):
            resp = await (
                client.get(url) if body is None else client.post(url, json=body)
            )
    except (TimeoutError, httpx.RequestError, httpx.InvalidURL, ValueError):
        # Unreachable, or a malformed saved URL.
        return None
    if resp.status_code >= HTTP_STATUS_BAD_REQUEST:
        return None
    try:
        payload = resp.json()
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


async def fetch_ollama_models(
    hass: HomeAssistant, base_url: str, timeout_s: float = 5.0
) -> list[str] | None:
    """
    Return the model names an Ollama server lists, or None if it cannot say.

    None means unreachable, an HTTP error, or a reply that is not a model
    listing; an empty list is a server that answered and has no models.
    Checks that report a missing model must tell the two apart (#757).
    """
    payload = await _ollama_json(hass, base_url, "api/tags", timeout_s=timeout_s)
    models = payload.get("models") if payload is not None else None
    if not isinstance(models, list):
        return None
    names: list[str] = []
    for item in models:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("model")
        if isinstance(name, str) and name and name not in names:
            names.append(name)
    # Entries that carry no usable name (a proxy speaking a variant of the
    # API) say nothing about which models exist: unknown, not "none".
    if models and not names:
        return None
    return names


async def fetch_ollama_embedding_dims(
    hass: HomeAssistant, base_url: str, model: str, timeout_s: float = 5.0
) -> int | None:
    """
    Return the vector size an Ollama model produces, or None if unknown.

    /api/show reports it as ``<architecture>.embedding_length`` in the model
    info. None for an unreachable server, a model it does not have, or a
    reply without that field, so callers skip the check rather than guess.
    """
    if not model:
        return None
    payload = await _ollama_json(
        hass, base_url, "api/show", body={"model": model}, timeout_s=timeout_s
    )
    info = payload.get("model_info") if payload is not None else None
    if not isinstance(info, dict):
        return None
    arch = info.get("general.architecture")
    dims = info.get(f"{arch}.embedding_length") if isinstance(arch, str) else None
    # bool is an int; a size of True is not a size.
    if isinstance(dims, int) and not isinstance(dims, bool) and dims > 0:
        return dims
    return None


async def ollama_embedding_dims(
    hass: HomeAssistant, urls: Sequence[str], model: str
) -> dict[str, int]:
    """
    Map each server that reports a vector size for ``model`` to that size.

    Servers that do not report one are left out: they are unmeasured, which
    callers must not read as either the right or the wrong size.
    """
    sizes = await asyncio.gather(
        *(fetch_ollama_embedding_dims(hass, url, model) for url in urls)
    )
    return {
        url: dims for url, dims in zip(urls, sizes, strict=True) if dims is not None
    }


def format_embedding_dims(wrong: Mapping[str, int]) -> tuple[str, str]:
    """
    Spell ``wrong`` servers and their sizes for the ``url``/``dims`` placeholders.

    When the servers disagree, each server carries its own size so a message
    never pairs a server with another one's size.
    """
    sizes = sorted(set(wrong.values()))
    if len(sizes) == 1:
        return ", ".join(redact_url(url) for url in wrong), str(sizes[0])
    servers = ", ".join(f"{redact_url(url)} ({dims})" for url, dims in wrong.items())
    return servers, ", ".join(str(size) for size in sizes)


async def list_ollama_models(
    hass: HomeAssistant, base_url: str, timeout_s: float = 5.0
) -> list[str]:
    """Return available Ollama model names for the given base URL."""
    return await fetch_ollama_models(hass, base_url, timeout_s) or []


_OLLAMA_DEFAULT_REGISTRY = "registry.ollama.ai/"
_OLLAMA_DEFAULT_NAMESPACE = "library/"


def ollama_model_key(name: str) -> str:
    """
    Spell a model name the way Ollama resolves it, for comparison only.

    Ollama matches names case-insensitively, fills in its default registry and
    ``library/`` namespace, and reads an untagged name as ``:latest``; /api/tags
    lists the short form ("mxbai-embed-large:latest").
    """
    key = name.strip().casefold()
    key = key.removeprefix(_OLLAMA_DEFAULT_REGISTRY)
    key = key.removeprefix(_OLLAMA_DEFAULT_NAMESPACE)
    # The tag colon follows the last path segment; an earlier colon belongs to
    # a registry host:port ("myregistry:5000/lib/model").
    return key if ":" in key.rsplit("/", 1)[-1] else f"{key}:latest"


# The weights layer of an Ollama model, as /api/show's modelfile names it
# (a Windows server writes the path with backslashes).
_OLLAMA_WEIGHTS_RE = re.compile(r"blobs[/\\]sha256[-:]([0-9a-f]{64})")


def builds_differ(a: str | None, b: str | None) -> bool:
    """Return True only for two known build digests that differ."""
    return a is not None and b is not None and a != b


async def fetch_ollama_model_digest(
    hass: HomeAssistant, base_url: str, model: str, timeout_s: float = 5.0
) -> str | None:
    """
    Return the digest of ``model``'s weights on an Ollama server, or None.

    Two servers can hold the same tag in different builds (another pull, a
    quantization), which embed differently (#855). The weights blob that
    /api/show's modelfile names identifies the vectors; the manifest digest
    is not used, since it also changes when only the template or parameters
    do. None when the server cannot say: unknown, never another build.
    """
    shown = await _ollama_json(
        hass,
        base_url,
        "api/show",
        body={"model": model, "name": model},
        timeout_s=timeout_s,
    )
    modelfile = shown.get("modelfile") if shown is not None else None
    if not isinstance(modelfile, str):
        return None
    for line in modelfile.splitlines():
        if line.startswith("FROM ") and (found := _OLLAMA_WEIGHTS_RE.search(line)):
            return found.group(1)
    return None


async def ollama_model_digests(
    hass: HomeAssistant, urls: Sequence[str], model: str, *, timeout_s: float = 5.0
) -> dict[str, str]:
    """Map each server that reports a digest for ``model`` to it."""
    digests = await asyncio.gather(
        *(fetch_ollama_model_digest(hass, url, model, timeout_s) for url in urls)
    )
    return {url: d for url, d in zip(urls, digests, strict=True) if d is not None}


def ollama_model_installed(model: str, installed: list[str]) -> bool:
    """
    Return True if ``model`` is among the names /api/tags returned.

    A digest-pinned name ("model@sha256:...") is not listed by digest, so it
    cannot be checked and is reported installed rather than refused.
    """
    if "@" in model:
        return True
    wanted = ollama_model_key(model)
    return any(ollama_model_key(name) == wanted for name in installed)


async def validate_openai_key(
    hass: HomeAssistant, api_key: str, timeout_s: float = 10.0
) -> None:
    """Validate that an OpenAI API key is authorized and reachable."""
    if not api_key:
        return
    client = get_async_client(hass)
    try:
        async with asyncio.timeout(timeout_s):
            resp = await client.get(
                "https://api.openai.com/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
    except (TimeoutError, httpx.RequestError) as err:
        LOGGER.debug("OpenAI connectivity exception: %s", safe_error_text(err))
        raise CannotConnectError from err
    else:
        if resp.status_code == HTTP_STATUS_UNAUTHORIZED:
            raise InvalidAuthError(_http_status(resp))
        if resp.status_code >= HTTP_STATUS_BAD_REQUEST:
            raise CannotConnectError(_http_status(resp))


# Statuses that mean "nothing serves this path here" rather than "your request
# was wrong". The capability probe sends a deliberately empty body, so every
# other error status still proves the route exists and is what makes the probe
# able to tell a wrong base URL from a server that merely rejected the probe.
_ROUTE_ABSENT_STATUSES = frozenset(
    {
        HTTP_STATUS_WEBPAGE_NOT_FOUND,
        HTTP_STATUS_METHOD_NOT_ALLOWED,
        HTTP_STATUS_NOT_IMPLEMENTED,
    }
)


def _is_model_catalog(resp: HAResponse) -> bool:
    """
    Whether a 200 response is actually an OpenAI model catalog.

    A status code alone proves only that something is listening. A single-page
    app whose catch-all route serves ``index.html`` answers ``/v1/models`` with
    a 200 and no API behind it (Open WebUI does this), which used to read as a
    working endpoint and then failed on every runtime call. Shape checking is
    deliberately loose — a bare list, or a dict carrying ``data`` or the
    ``object: list`` marker, all count — because the caller falls back to
    probing the real route when this says no, so a server with an unusual but
    genuine catalog is not rejected on this evidence alone.
    """
    try:
        payload = resp.json()
    except ValueError:
        return False
    if isinstance(payload, list):
        return True
    if not isinstance(payload, dict):
        return False
    if isinstance(payload.get("data"), list):
        return True
    return payload.get("object") == "list"


async def _probe_openai_compatible_route(
    hass: HomeAssistant,
    url: str,
    headers: dict[str, str],
    timeout_s: float,
) -> None:
    """
    Prove a specific OpenAI-compatible route is served, or raise.

    The body is empty on purpose: the question is whether the route exists,
    not whether it can do work, and an empty body cannot synthesize speech or
    transcribe anything. A well-formed server answers 400/422 to it, which is
    proof enough; only 404/405/501 mean the URL points somewhere that does not
    serve this API.
    """
    client = get_async_client(hass)
    try:
        async with asyncio.timeout(timeout_s):
            resp = await client.post(url, headers=headers, json={})
    except (TimeoutError, httpx.RequestError) as err:
        LOGGER.debug(
            "OpenAI-compatible capability probe exception: %s", safe_error_text(err)
        )
        raise CannotConnectError from err
    if resp.status_code == HTTP_STATUS_UNAUTHORIZED:
        LOGGER.debug(
            "OpenAI-compatible capability probe unauthorized: %s", redact_url(url)
        )
        raise InvalidAuthError
    if resp.status_code in _ROUTE_ABSENT_STATUSES:
        LOGGER.debug(
            "OpenAI-compatible capability probe: %s is not served here (HTTP %s)",
            redact_url(url),
            resp.status_code,
        )
        raise CannotConnectError
    LOGGER.debug(
        "OpenAI-compatible capability probe: %s is served (HTTP %s)",
        redact_url(url),
        resp.status_code,
    )


async def validate_openai_compatible_url(
    hass: HomeAssistant,
    base_url: str,
    api_key: str | None = None,
    timeout_s: float = 10.0,
    *,
    capability_path: str | None = None,
) -> None:
    """
    Validate an OpenAI-compatible endpoint, by catalog or by capability.

    The model catalog (``/v1/models``) is the primary probe because every
    general-purpose server implements it. Audio-only servers need not:
    Chatterbox-TTS-Server answers 404 there while serving ``/v1/audio/speech``
    correctly. Callers that know which route they will actually use therefore
    pass ``capability_path``; when the catalog probe fails with anything other
    than an authorization error, that route is probed instead and decides the
    outcome. Without ``capability_path`` a failed catalog probe is final.
    """
    if not base_url:
        raise CannotConnectError
    base = normalize_openai_compatible_base_url(base_url)
    url = base + "/models"
    headers: dict[str, str] = {}
    if api_key and api_key != "none":
        headers["Authorization"] = f"Bearer {api_key}"
    client = get_async_client(hass)
    try:
        async with asyncio.timeout(timeout_s):
            resp = await client.get(url, headers=headers)
    except (TimeoutError, httpx.RequestError) as err:
        LOGGER.debug(
            "OpenAI-compatible connectivity exception: %s", safe_error_text(err)
        )
        # The host itself is unreachable, so the capability route cannot be
        # reachable either — no second probe.
        raise CannotConnectError from err
    if resp.status_code == HTTP_STATUS_UNAUTHORIZED:
        raise InvalidAuthError
    if resp.status_code < HTTP_STATUS_BAD_REQUEST:
        if _is_model_catalog(resp):
            return
        LOGGER.debug(
            "OpenAI-compatible model catalog probe answered HTTP %s at %s but the "
            "body is not a model catalog; treating it as absent",
            resp.status_code,
            redact_url(url),
        )
    else:
        LOGGER.debug(
            "OpenAI-compatible model catalog probe failed (HTTP %s): %s",
            resp.status_code,
            redact_url(url),
        )
    if capability_path is None:
        raise CannotConnectError
    await _probe_openai_compatible_route(
        hass, base + capability_path, headers, timeout_s
    )


async def openai_compatible_healthy(
    hass: HomeAssistant,
    base_url: str | None,
    api_key: str | None = None,
    timeout_s: float = 2.0,
) -> bool:
    """Return True if an OpenAI-compatible endpoint is reachable, False otherwise."""
    if not base_url:
        LOGGER.debug("OpenAI-compatible health check skipped: not configured.")
        return False
    try:
        await validate_openai_compatible_url(
            hass,
            base_url,
            api_key,
            timeout_s,
            capability_path=OPENAI_CHAT_COMPLETIONS_PATH,
        )
    except (CannotConnectError, InvalidAuthError) as err:
        LOGGER.warning(
            "OpenAI-compatible health check failed (%s): %s",
            redact_url(base_url),
            health_failure_reason(err),
        )
        return False
    else:
        return True


async def validate_gemini_key(
    hass: HomeAssistant, api_key: str, timeout_s: float = 10.0
) -> None:
    """Validate that a Gemini API key is authorized and reachable."""
    if not api_key:
        return
    client = get_async_client(hass)
    try:
        async with asyncio.timeout(timeout_s):
            # Key goes in a header, not the query string: a key in the URL leaks
            # into every exception message and log line that quotes the request.
            resp = await client.get(
                "https://generativelanguage.googleapis.com/v1/models",
                headers={"x-goog-api-key": api_key},
            )
    except (TimeoutError, httpx.RequestError) as err:
        LOGGER.debug("Gemini connectivity exception: %s", safe_error_text(err))
        raise CannotConnectError from err
    else:
        # Google reports a bad, blocked or unauthorized key as 400/401/403 --
        # reporting those as "cannot connect" sends users hunting a network
        # problem they do not have.
        if resp.status_code in (
            HTTP_STATUS_BAD_REQUEST,
            HTTP_STATUS_UNAUTHORIZED,
            HTTP_STATUS_FORBIDDEN,
        ):
            raise InvalidAuthError(_http_status(resp))
        if resp.status_code >= HTTP_STATUS_BAD_REQUEST:
            raise CannotConnectError(_http_status(resp))


async def validate_anthropic_key(
    hass: HomeAssistant, api_key: str, timeout_s: float = 10.0
) -> None:
    """Validate that an Anthropic API key is authorized and reachable."""
    if not api_key:
        return
    client = get_async_client(hass)
    try:
        async with asyncio.timeout(timeout_s):
            resp = await client.get(
                "https://api.anthropic.com/v1/models",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
            )
    except (TimeoutError, httpx.RequestError) as err:
        LOGGER.debug("Anthropic connectivity exception: %s", safe_error_text(err))
        raise CannotConnectError from err
    else:
        if resp.status_code == HTTP_STATUS_UNAUTHORIZED:
            raise InvalidAuthError(_http_status(resp))
        if resp.status_code >= HTTP_STATUS_BAD_REQUEST:
            raise CannotConnectError(_http_status(resp))


async def anthropic_healthy(
    hass: HomeAssistant, api_key: str | None, timeout_s: float = 2.0
) -> bool:
    """Return True if Anthropic API is reachable, False otherwise."""
    if not api_key:
        LOGGER.debug("Anthropic health check skipped: not configured.")
        return False
    try:
        await validate_anthropic_key(hass, api_key, timeout_s)
    except (CannotConnectError, InvalidAuthError) as err:
        LOGGER.warning("Anthropic health check failed: %s", health_failure_reason(err))
        return False
    else:
        return True


async def validate_face_api_url(
    hass: HomeAssistant, base_url: str, timeout_s: float = 10.0
) -> None:
    """Validate that the face-recognition API endpoint is reachable."""
    if not base_url:
        return
    base_url = ensure_http_url(base_url)
    client = get_async_client(hass)
    try:
        async with asyncio.timeout(timeout_s):
            status_url = face_api_url(base_url, "status")
            resp = await face_api_request(lambda: client.get(status_url))
    except (TimeoutError, httpx.RequestError) as err:
        LOGGER.debug("Face API connectivity exception: %s", safe_error_text(err))
        raise CannotConnectError from err
    else:
        if resp.status_code >= HTTP_STATUS_BAD_REQUEST:
            raise CannotConnectError


# The flows stop waiting for the database test after this long, whatever
# the server or the driver does, so nothing can hold a setup flow (#765). The
# connection gets startup's connect timeout (`database_guard`), unless the
# URI sets its own, and the query a statement timeout (5 s), so a slow but
# healthy server fails cleanly before the deadline.
_DB_PROBE_DEADLINE_S = 20.0
_DB_PROBE_CONNECT_TIMEOUT_S = 10


def mark_tool_index_stale(hass: HomeAssistant, runtime_data: Any) -> None:
    """
    Make the next indexing pass rebuild the tool vectors.

    For a change in what embeds: the vectors in the index no longer compare
    with what queries embed to. A build in flight used the old embedder; left
    to finish, it would declare that index ready.
    """
    runtime_data.tool_content_hashes.clear()
    runtime_data.tool_index_ready = False
    runtime_data.tool_index_failed = False
    runtime_data.tool_index_retry_after = 0.0  # Another embedder (#969).
    task = runtime_data.tool_index_task
    if task is not None and not task.done():
        task.cancel()
    async_dispatcher_send(hass, SIGNAL_TOOL_INDEX_UPDATED, "stale", 0)


async def _db_probe_connect(db_uri: str) -> None:
    """
    Connect with ``db_uri`` exactly as given, run ``SELECT 1`` and close.

    The statement timeout is set on the connection, not passed as the
    ``options`` startup parameter, which would replace any ``options`` the
    user set and test other settings than startup uses.
    """
    params = parse_qs(urlparse(db_uri).query)
    kwargs: dict[str, Any] = (
        {}
        if "connect_timeout" in params
        else {"connect_timeout": _DB_PROBE_CONNECT_TIMEOUT_S}
    )
    # The deadline in the caller stops waiting; this ends the connection (#937).
    kwargs.update(db_client_keepalives(db_uri))
    conn = await psycopg.AsyncConnection.connect(db_uri, **kwargs)
    try:
        async with conn.cursor() as cur:
            await cur.execute("SET statement_timeout = 5000")
            await cur.execute("SELECT 1")
            await cur.fetchone()
    finally:
        await conn.close()


# Tests replace this to skip the network; the URI checks still run.
_db_probe = _db_probe_connect


def db_uri_is_well_formed(db_uri: str) -> bool:
    """
    Return whether ``db_uri`` is a PostgreSQL URI naming a host and database.

    A host such as ``[db`` makes ``urlparse`` raise; that is not well formed
    either.
    """
    try:
        parsed = urlparse(db_uri)
        host = parsed.hostname
    except ValueError:
        return False
    return (
        parsed.scheme.startswith("postgres")
        and bool(host)
        and bool(parsed.path)
        and parsed.path != "/"
    )


def _consume_result(task: asyncio.Task[None]) -> None:
    """Retrieve an abandoned probe's outcome so it is never logged as lost."""
    if not task.cancelled():
        task.exception()


async def validate_db_uri(hass: HomeAssistant, db_uri: str) -> None:  # noqa: ARG001 - kept for callers
    """
    Validate a PostgreSQL connection URI by connecting and running a query.

    A malformed URI, a refused connection, a rejected sign-in, a host name
    that cannot be resolved or encoded, a failed query and a test that does
    not finish within ``_DB_PROBE_DEADLINE_S`` all raise
    ``CannotConnectError``. The deadline holds even where psycopg catches
    the cancellation and waits on the server again: the probe runs as its
    own task, which is left to finish and close its connection.
    """
    if not db_uri:
        return
    if not db_uri_is_well_formed(db_uri):
        raise CannotConnectError

    task = asyncio.ensure_future(_db_probe(db_uri))
    done, _pending = await asyncio.wait({task}, timeout=_DB_PROBE_DEADLINE_S)
    if not done:
        task.cancel()
        task.add_done_callback(_consume_result)
        raise CannotConnectError
    try:
        task.result()
    except (psycopg.Error, OSError, ValueError) as err:
        raise CannotConnectError from err


# ---------------------------
# Ollama "thinking"/reasoning
# ---------------------------


# 'reasoning' may be boolean or an effort level required by gpt-oss.
type ReasoningValue = bool | Literal["low", "medium", "high"]


@lru_cache(maxsize=128)
def _guess_ollama_reasoning(model: str) -> tuple[bool, ReasoningValue]:
    """
    Zero-network heuristic to decide if a model probably supports reasoning.

    Returns:
        (True, OLLAMA_GPT_EFFORT)  for gpt-oss models
        (True, True)               for boolean-style models
        (False, False)             for others

    """
    m = model.lower()

    # Normalize: drop digest, tag, and any registry/user prefix
    base = m.split("@", 1)[0].split(":", 1)[0].rsplit("/", 1)[-1]

    # Special-case: qwen3* can reason EXCEPT qwen3-vl*
    if base.startswith("qwen3") and not base.startswith("qwen3-vl"):
        return True, True

    if OLLAMA_OSS_TAG in m:
        return True, OLLAMA_GPT_EFFORT

    if any(tag in m for tag in OLLAMA_BOOL_HINT_TAGS):
        return True, True

    return False, False


# Whether each Ollama model can think, as its server reported at setup, keyed
# by (server, ollama_model_key) (#1141). Per server: another server may hold
# an older build of a tag, or another model under it. A model is left out when
# its server did not report capabilities (unreachable at setup, or an older
# Ollama build that lists none); the name heuristic then decides.
_OLLAMA_THINKING: dict[tuple[str, str], bool] = {}
_OLLAMA_SHOW_CONCURRENCY = 4

# The models each Ollama server listed at setup, as ollama_model_key spells
# them, keyed by server (#1107). A server that does not answer keeps what it
# listed last.
_OLLAMA_INSTALLED: dict[str, frozenset[str]] = {}


def _ollama_server_key(url: str) -> str:
    """Spell an Ollama server URL the way setup keys its clients."""
    return normalized_ollama_url(url) or url


def _installed_from_tags(payload: Any) -> frozenset[str] | None:
    """Return the models /api/tags lists, or None when that is no answer."""
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return None
    return frozenset(
        ollama_model_key(name)
        for item in models
        if isinstance(item, dict)
        and isinstance(name := item.get("name") or item.get("model"), str)
        and name
    )


def pick_ollama_default(category: str, installed: Iterable[str]) -> str | None:
    """
    Return the default Ollama model for a server holding these models.

    The recommended model, unless the server has only the one recommended
    before (#1107): an update must not point an existing install at a model
    nobody pulled.
    """
    recommended = (
        MODEL_CATEGORY_SPECS.get(category, {})
        .get("recommended_models", {})
        .get("ollama")
    )
    former = FORMER_OLLAMA_MODELS.get(category)
    if not recommended or not former:
        return recommended
    keys = {ollama_model_key(name) for name in installed}
    if ollama_model_key(recommended) not in keys and ollama_model_key(former) in keys:
        return former
    return recommended


def default_ollama_model(category: str, base_url: str) -> str | None:
    """
    Return the Ollama model a category runs on a server when none is saved.

    ``pick_ollama_default`` over the models the server listed at setup. A
    saved name never gets here.
    """
    installed = _OLLAMA_INSTALLED.get(_ollama_server_key(base_url), frozenset())
    model = pick_ollama_default(category, installed)
    if model is not None and model == FORMER_OLLAMA_MODELS.get(category):
        LOGGER.info(
            "Ollama at %s does not have the default %s model; using %s, the "
            "earlier default, which it has. To switch, pull %s there and "
            "reload the integration.",
            redact_url(base_url),
            category,
            model,
            pick_ollama_default(category, ()),
        )
    return model


def _ollama_thinks(caps: Any) -> bool | None:
    """
    Return whether a capabilities list says the model thinks, or None.

    Only a non-empty list says anything: a proxy or an older build may send an
    empty one, and reading that as "cannot think" would stop think=false
    reaching a model that thinks.
    """
    if not isinstance(caps, list) or not caps:
        return None
    return "thinking" in caps


def _ollama_thinking_from_tags(
    payload: Mapping[str, Any] | None,
) -> tuple[dict[str, bool], list[str]]:
    """
    Read /api/tags: what each model's capabilities say, and the names they don't.

    Returns the thinking map, keyed by model, and the names /api/tags lists
    without usable capabilities, for /api/show to answer.
    """
    models = payload.get("models") if payload is not None else None
    found: dict[str, bool] = {}
    unknown: list[str] = []
    for item in models if isinstance(models, list) else []:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("model")
        if not isinstance(name, str) or not name:
            continue
        thinks = _ollama_thinks(item.get("capabilities"))
        if thinks is None:
            unknown.append(name)
        else:
            found[ollama_model_key(name)] = thinks
    return found, unknown


async def async_load_ollama_thinking(
    hass: HomeAssistant, urls: Sequence[str], *, timeout_s: float = 2.0
) -> None:
    """
    Learn which models on these Ollama servers can think (#1141).

    Also records which models each server has, for ``default_ollama_model``.
    Replaces what an earlier setup learned, except that a server that does not
    answer keeps its model list. ``reasoning_field`` then sends
    ``reasoning: False`` to every model its server reports as thinking,
    whatever its name, and never to one it reports as not thinking (some
    builds reject it there, #473). Newer builds list capabilities in
    /api/tags; for a model listed without them, /api/show is asked, all in
    parallel. The timeout matches the health check's, since these servers
    just answered it.
    """

    async def _ask(url: str, path: str, body: dict[str, Any] | None) -> Any:
        # Optional knowledge: nothing here may fail setup, so any error is
        # "the server did not say" and the name heuristic covers the model.
        try:
            return await _ollama_json(hass, url, path, body=body, timeout_s=timeout_s)
        except Exception as err:  # noqa: BLE001
            LOGGER.debug(
                "Could not read Ollama model capabilities from %s: %s",
                redact_url(url),
                type(err).__name__,
            )
            return None

    payloads = await asyncio.gather(*(_ask(url, "api/tags", None) for url in urls))
    for url, payload in zip(urls, payloads, strict=True):
        if (installed := _installed_from_tags(payload)) is not None:
            _OLLAMA_INSTALLED[_ollama_server_key(url)] = installed
    listed = [_ollama_thinking_from_tags(payload) for payload in payloads]
    to_show = [
        (url, name)
        for url, (_, unknown) in zip(urls, listed, strict=True)
        for name in unknown
    ]
    # A few at a time: a server may hold dozens of models.
    limit = asyncio.Semaphore(_OLLAMA_SHOW_CONCURRENCY)

    async def _show(url: str, name: str) -> Any:
        async with limit:
            return await _ask(url, "api/show", {"model": name})

    shown = await asyncio.gather(*(_show(url, name) for url, name in to_show))
    _OLLAMA_THINKING.clear()
    for url, (found, _) in zip(urls, listed, strict=True):
        server = _ollama_server_key(url)
        _OLLAMA_THINKING.update({(server, key): v for key, v in found.items()})
    for (url, name), payload in zip(to_show, shown, strict=True):
        thinks = _ollama_thinks(payload.get("capabilities") if payload else None)
        if thinks is not None:
            _OLLAMA_THINKING[(_ollama_server_key(url), ollama_model_key(name))] = thinks
    for url in urls:
        server = _ollama_server_key(url)
        if not any(key[0] == server for key in _OLLAMA_THINKING):
            LOGGER.debug(
                "Ollama at %s reported no model capabilities; whether its models "
                "can think is judged by their names.",
                redact_url(url),
            )


def _ollama_reasoning_support(
    model: str, base_url: str | None
) -> tuple[bool, ReasoningValue]:
    """
    Return whether ``model`` can think and the value that turns thinking on.

    Its server's report wins over the name heuristic, which covers a model
    that server did not report on, or a call that names no server. gpt-oss
    keeps its effort value.
    """
    guessed = _guess_ollama_reasoning(model)
    thinks = (
        _OLLAMA_THINKING.get((_ollama_server_key(base_url), ollama_model_key(model)))
        if base_url
        else None
    )
    if thinks is None:
        return guessed
    if not thinks:
        return False, False
    return True, guessed[1] if guessed[0] else True


def reasoning_field(
    *,
    model: str,
    enabled: Any,
    base_url: str | None = None,
) -> dict[str, ReasoningValue]:
    """
    Return {'reasoning': value} for models that support thinking.

    Explicitly passes False when disabled so ChatOllama does not fall back to
    the model's default (which for Qwen3-family is thinking-on). For gpt-oss
    models a configured effort string passes through verbatim; boolean-style
    models treat any truthy value as on. Whether a model can think comes from
    the capabilities its server (``base_url``) reported at setup, else from
    its name.
    """
    supported, value = _ollama_reasoning_support(model, base_url)
    if not supported:
        return {}
    if not enabled:
        return {"reasoning": False}
    if value == OLLAMA_GPT_EFFORT and enabled in ("low", "medium", "high"):
        return {"reasoning": cast("ReasoningValue", enabled)}
    return {"reasoning": value}


_EFFORT_LEVELS = frozenset({"minimal", "low", "medium", "high"})

# GPT-6 effort values (OpenAI model pages, 2026-11): none, minimal and the
# rest are model-dependent. GPT-6 Astra, GPT-6.1 Sol and GPT-6.2 Astra and Sol
# (pages checked 2026-12-22) reject none (HTTP 400) and minimal; the other
# GPT-6 models accept none and no minimal.
_GPT6_EFFORT_LEVELS = frozenset({"low", "medium", "high", "xhigh", "max"})
_GPT6_NO_NONE_PREFIXES = (
    "gpt-6-astra",
    "gpt-6-sol",
    "gpt-6.1-sol",
    "gpt-6.2-astra",
    "gpt-6.2-sol",
)
_GPT5_MINOR_RE = re.compile(r"gpt-5\.(\d+)")
# OpenAI: "Starting with GPT-5.4, Chat Completions does not support tool calling
# with reasoning_effort values other than none."
_FIRST_GPT5_MINOR_ON_RESPONSES = 4
# OpenAI's o-series reasoning models: o1, o3, o4-mini and so on.
_O_SERIES_RE = re.compile(r"o\d")


def openai_uses_responses_api(model: Any) -> bool:
    """
    Return True for a cloud OpenAI model that must use the Responses API.

    GPT-6 and GPT-5.4 and later reject tool calls with reasoning on Chat
    Completions, and the *-pro and codex models are Responses-only. Every other
    model stays on Chat Completions, which the integration was built on.
    """
    name = str(model or "").lower()
    if name.startswith("gpt-6") or "codex" in name or name.endswith("-pro"):
        return True
    if "-pro-" in name:
        return True
    match = _GPT5_MINOR_RE.match(name)
    return bool(match and int(match.group(1)) >= _FIRST_GPT5_MINOR_ON_RESPONSES)


def _openai_takes_only_default_top_p(model: Any) -> bool:
    """
    Return True for an OpenAI reasoning model on Chat Completions.

    GPT-5 (but not `gpt-5-chat`) and the o-series accept only the default
    top_p and answer any other value with HTTP 400. langchain-openai drops a
    non-default temperature for GPT-5, but not top_p.
    """
    name = str(model or "").lower()
    if name.startswith("gpt-5"):
        return "chat" not in name
    return bool(_O_SERIES_RE.match(name))


def openai_api_configurable(model: Any) -> dict[str, Any]:
    """
    Return the per-call configurable entries that pick the OpenAI API for a model.

    A Responses model also gets no temperature or top_p: OpenAI's reasoning
    models accept only the default, and langchain-openai drops them for GPT-5
    only. A reasoning model on Chat Completions gets no top_p either
    (`_openai_takes_only_default_top_p`); other models keep the caller's
    sampling values.
    """
    if not openai_uses_responses_api(model):
        if _openai_takes_only_default_top_p(model):
            return {"use_responses_api": False, "top_p": None}
        return {"use_responses_api": False}
    return {"use_responses_api": True, "temperature": None, "top_p": None}


def _thinking_openai(
    reasoning: Any, effort: str | None, _budget: int | None, model: str
) -> dict[str, Any]:
    name = str(model or "").lower()
    if name.startswith("gpt-6"):
        accepts_none = not name.startswith(_GPT6_NO_NONE_PREFIXES)
        if reasoning is False or effort == "none":
            # Off: the lowest effort the model takes.
            return {"reasoning_effort": "none" if accepts_none else "low"}
        if effort == "minimal":
            return {"reasoning_effort": "low"}
        return {"reasoning_effort": effort} if effort in _GPT6_EFFORT_LEVELS else {}
    # Earlier cloud OpenAI models: only known effort levels are meaningful.
    # On/Off are not sent (a non-reasoning model such as gpt-4o rejects any
    # effort), and neither are free-form strings or GPT-6 levels.
    return {"reasoning_effort": effort} if effort in _EFFORT_LEVELS else {}


def _thinking_openai_compatible(
    reasoning: Any, effort: str | None, budget: int | None, _model: str
) -> dict[str, Any]:
    # llama.cpp/vLLM-style servers: 'reasoning_effort: none' plus
    # 'chat_template_kwargs.enable_thinking' cover both template styles;
    # unknown template variables are ignored, so sending both is safe.
    # Free-form effort strings (llama.cpp also understands e.g. "xhigh")
    # pass through verbatim - the server, not this code, owns the vocabulary.
    config: dict[str, Any] = {}
    extra_body: dict[str, Any] = {}
    if reasoning is False:
        config["reasoning_effort"] = "none"
        extra_body["chat_template_kwargs"] = {"enable_thinking": False}
    elif effort:
        config["reasoning_effort"] = effort
    else:
        extra_body["chat_template_kwargs"] = {"enable_thinking": True}
    if reasoning is not False and budget:
        # Per-request budget on recent llama.cpp servers; older servers
        # ignore unknown body fields.
        extra_body["thinking_budget_tokens"] = budget
    if extra_body:
        config["extra_body"] = extra_body
    return config


def _thinking_gemini(
    reasoning: Any, effort: str | None, budget: int | None, _model: str
) -> dict[str, Any]:
    # Only thinking_budget is expressible on the pinned stack:
    # google-ai-generativelanguage 0.10.0's ThinkingConfig protobuf has no
    # thinking_level field, so langchain-google-genai 3.1.0 crashes at proto
    # marshaling if that pydantic field is ever set - for every model,
    # Gemini 3-family included. Level control can land with the 4.x upgrade.
    if reasoning is False:
        return {"thinking_budget": 0}
    if effort is not None and effort not in _EFFORT_LEVELS:
        return {}
    # Effort levels have no budget-API equivalent; treat them as On.
    # -1 = dynamic thinking when no explicit budget is configured.
    return {"thinking_budget": budget or -1}


# The thinking budget a user set, read as an effort level for a model that
# only takes adaptive thinking (#932): there is no exact mapping, so the
# budget's three ranges pick the nearest level.
_ANTHROPIC_EFFORT_BY_BUDGET = ((2048, "low"), (8192, "medium"))
_ANTHROPIC_DEFAULT_EFFORT = "high"


def _anthropic_effort(budget: int | None) -> str:
    if budget:
        for ceiling, level in _ANTHROPIC_EFFORT_BY_BUDGET:
            if budget <= ceiling:
                return level
    return _ANTHROPIC_DEFAULT_EFFORT


_warned_anthropic_always_thinks: set[str] = set()


def _anthropic_thinking_off(model: str) -> dict[str, Any]:
    """
    Turn thinking off for ``model``, or say once that it cannot be (#1109).

    Claude 5 models think when nothing is sent, and most of them refuse
    ``thinking: disabled``, so an Off setting on one of those still thinks.
    """
    if not model_can_turn_thinking_off(model):
        if model not in _warned_anthropic_always_thinks:
            _warned_anthropic_always_thinks.add(model)
            LOGGER.warning(
                "Thinking is set to Off, but Anthropic model %s always thinks; "
                "it still thinks, at its default depth. To have no thinking, "
                "pick claude-haiku-5-5 or a Claude 4 model",
                model,
            )
        return {}
    return thinking_off_configurable(model)


def _thinking_anthropic(
    reasoning: Any, _effort: str | None, budget: int | None, model: str
) -> dict[str, Any]:
    if reasoning is False:
        return _anthropic_thinking_off(model)
    # Only an explicit On enables extended thinking; effort strings can only
    # arrive as stale data from another provider type and must not enable it.
    if reasoning is not True:
        return {}
    budget_tokens = min(
        max(budget or 0, ANTHROPIC_THINKING_MIN_BUDGET),
        ANTHROPIC_THINKING_MAX_BUDGET,
    )
    if model_is_adaptive_only(model):
        # Opus 4.7 and later reject budget_tokens and temperature: adaptive
        # thinking, its depth set by an effort level (#932). Thinking counts
        # against max_tokens, so it keeps the room the budget gave, and at
        # least the default.
        return {
            "thinking": {"type": "adaptive"},
            "reasoning_effort": _anthropic_effort(budget),
            "max_tokens": max(
                budget_tokens + ANTHROPIC_THINKING_RESPONSE_TOKENS,
                ANTHROPIC_DEFAULT_MAX_TOKENS,
            ),
        }
    # Extended thinking requires max_tokens > budget_tokens and
    # temperature=1; these override the feature-level temperature.
    # core/anthropic_client.py drops temperature again under anthropic>=2,
    # whose API version rejects it (#929).
    return {
        "thinking": {"type": "enabled", "budget_tokens": budget_tokens},
        "max_tokens": budget_tokens + ANTHROPIC_THINKING_RESPONSE_TOKENS,
        "temperature": 1,
    }


_THINKING_BUILDERS: dict[
    str, Callable[[Any, str | None, int | None, str], dict[str, Any]]
] = {
    "openai": _thinking_openai,
    "openai_compatible": _thinking_openai_compatible,
    "gemini": _thinking_gemini,
    "anthropic": _thinking_anthropic,
}


def thinking_configurable(
    *,
    provider_type: str,
    reasoning: Any,
    budget: int | None = None,
    model: str = "",
) -> dict[str, Any]:
    """
    Map the canonical chat thinking setting to provider configurable fields.

    Canonical ``reasoning`` values: ``None`` (provider default - send nothing),
    ``False`` (explicitly off), ``True`` (explicitly on), or an effort-level
    string. ``budget`` is a thinking-token budget honored where the provider
    API has one; ``model`` steers model-family mappings (Gemini 3 levels).

    Ollama is handled separately via :func:`reasoning_field` (its value depends
    on whether the model can think); this helper returns ``{}`` for it.
    """
    if reasoning is None:
        return {}
    effort = reasoning if isinstance(reasoning, str) else None
    builder = _THINKING_BUILDERS.get(provider_type)
    if builder is None:
        return {}
    return builder(reasoning, effort, budget, model)


_warned_gemini_routes: set[str] = set()


def gemini_served_model(model: Any) -> str:
    """
    Return the Gemini model Google serves for ``model``.

    A deprecated ID in GEMINI_AUTO_ROUTED_MODELS is answered by its
    replacement, and that name is sent instead so the client library applies
    the served model's handling (Gemini 3 thought signatures). Any other name
    is returned unchanged.
    """
    name = str(model or "")
    bare = name.lower().removeprefix("models/")
    return GEMINI_AUTO_ROUTED_MODELS.get(bare, name)


def is_gemini_3_or_later(model: Any) -> bool:
    """Return True when the served model is Gemini 3-family (or later)."""
    return "gemini-3" in gemini_served_model(model).lower()


def _warn_gemini_route_once(model: Any) -> None:
    """Log once per name that a saved Gemini ID is served by another model."""
    name = str(model or "").lower().removeprefix("models/")
    served = GEMINI_AUTO_ROUTED_MODELS.get(name)
    if served is None or name in _warned_gemini_routes:
        return
    _warned_gemini_routes.add(name)
    LOGGER.warning(
        (
            "Gemini model %s is deprecated; Google answers its requests with "
            "%s, so that model is used. Choose %s (or another listed model) "
            "in each feature that uses %s to make that explicit."
        ),
        model,
        served,
        served,
        model,
    )


def gemini_sampling_configurable(
    *,
    model: Any,
    temperature: Any,
    top_p: float | None,
    recommended_temperature: Any,
) -> dict[str, Any]:
    """
    Return sampling configurable entries (temperature/top_p) for a Gemini model.

    Google strongly recommends keeping Gemini 3 models at their default
    temperature of 1.0 - lower values can cause looping or degraded
    reasoning - and the per-feature recommended default (0.2) predates
    Gemini 3. When the configured temperature still equals that recommended
    default, it is not a deliberate per-model choice: bind 1.0 explicitly
    (the configurable-fields path reconstructs the model with every field
    set, so the library's own not-explicitly-set default of 1.0 never
    applies) and unset top_p (None is dropped from the request, deferring
    to the API default). An explicitly customized temperature is honored,
    with a warning pointing at Google's guidance.

    Pre-Gemini-3 models keep the configured values unchanged. A deprecated
    ID that Google routes to a Gemini 3 model counts as that model.
    """
    _warn_gemini_route_once(model)
    if (
        not is_gemini_3_or_later(model)
        or temperature is None
        or recommended_temperature is None
    ):
        return {"temperature": temperature, "top_p": top_p}
    if temperature == recommended_temperature:
        return {"temperature": GEMINI_3_RECOMMENDED_TEMPERATURE, "top_p": None}
    if temperature != GEMINI_3_RECOMMENDED_TEMPERATURE:
        LOGGER.warning(
            (
                "Gemini model %s is configured with temperature %s; Google "
                "recommends leaving Gemini 3 models at their default "
                "temperature of %s to avoid looping or degraded reasoning."
            ),
            model,
            temperature,
            GEMINI_3_RECOMMENDED_TEMPERATURE,
        )
    return {"temperature": temperature, "top_p": top_p}


def extract_final(
    raw: str | list[Any],
    max_chars: int | None = None,
    *,
    collapse_whitespace: bool = True,
) -> str:
    """
    Return plain text with <think> blocks removed.

    ``collapse_whitespace`` (default True) folds every whitespace run into a
    single space and joins content blocks with a space, which is what the
    one-line consumers want (notifications, triage/discovery verdicts,
    explanations, video summaries).

    The conversation agent must pass False. Its text is rendered as markdown in
    the chat UI and is also compared byte-for-byte against the streamed copy to
    detect a mid-stream model fallback, so with False this returns the model's
    text verbatim apart from removed <think> blocks: whitespace runs, leading
    and trailing whitespace, and the block join all match what the streaming
    path delivers to HA's chat_log. Collapsing instead made that comparison
    fire on every multi-line turn and flattened the reply (issue #628).
    """
    if not raw:
        return ""
    if isinstance(raw, list):
        # Anthropic returns one text block per contiguous run of text, and the
        # streaming path emits one delta per block which HA's chat_log
        # concatenates with no separator. The agent path must join the same way
        # or its copy differs from the streamed one by the separator alone. The
        # one-line callers keep the space so adjacent blocks cannot run
        # together in a notification.
        raw = (" " if collapse_whitespace else "").join(
            part["text"]
            for part in raw
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    # Remove any leaked reasoning, a bare </think> first (#1017).
    s, orphan_removed = _ORPHAN_THINK.subn("", raw)
    s, think_blocks_removed = _THINK_BLOCK.subn("", s)
    think_blocks_removed += orphan_removed
    if collapse_whitespace:
        s = re.sub(r"\s+", " ", s).strip()
    elif think_blocks_removed:
        # Strip only the whitespace the removed <think> block left behind. The
        # model's own leading and trailing whitespace has to survive, or the
        # agent copy differs from the streamed copy on any reply that ends in a
        # newline (most of them) and the fallback check fires anyway (#628).
        s = s.strip()
    # Char-limit (if specified)
    if max_chars is None:
        return s
    if len(s) <= max_chars:
        return s
    segment = s[:max_chars]
    last_space = _LAST_WHITESPACE.search(segment)
    if last_space is not None and last_space.start() > 0:
        segment = segment[: last_space.start()]
    return _TRAILING_PUNCT_OR_SPACE.sub("", segment)


_CODE_FENCE = "```"
# A fence's language tag, as in ```json.
_FENCE_LANGUAGE = re.compile(r"[A-Za-z0-9_+-]*")


def loads_model_json_object(text: str) -> dict[str, Any]:
    """
    Return the JSON object a model reply consists of, or raise ``ValueError``.

    Told to answer in JSON only, Ollama in JSON mode returns the object bare,
    while Claude and Gemini often wrap it in a Markdown fence (```json ... ```)
    (#1114). Exactly two shapes are accepted: the whole reply is a JSON object,
    or the whole reply is one fence around a JSON object.

    Anything else raises, including an object with a sentence before or after
    it. Hunting for the object inside prose was tried and dropped: whatever
    the rule, an example or hypothetical object could be taken for the answer
    ("I would return {"decision": "suppress"}, but my decision is notify"),
    and in Sentinel triage that hides a real alert (#1114 review). The check
    is linear, since this runs on Home Assistant's event loop.
    """
    body = text.strip()
    if body.startswith(_CODE_FENCE):
        inner = body[len(_CODE_FENCE) : -len(_CODE_FENCE)]
        if (
            len(body) < 2 * len(_CODE_FENCE)
            or not body.endswith(_CODE_FENCE)
            or _CODE_FENCE in inner
        ):
            msg = "the model reply is not one fenced JSON object"
            raise ValueError(msg)
        body = _FENCE_LANGUAGE.sub("", inner.lstrip(), count=1).strip()
    try:
        payload = json.loads(body)
    # RecursionError: deep nesting. ValueError: bad JSON (a cut-off reply, or
    # text around the object), or an integer past Python's digit limit
    # (agent/helpers.loads_or_none, #1007).
    except (ValueError, RecursionError) as err:
        msg = "the model reply is not a JSON object"
        raise ValueError(msg) from err
    if not isinstance(payload, dict):
        msg = "the model reply is JSON but not an object"
        # ValueError, not TypeError: callers treat every unusable reply alike.
        raise ValueError(msg)  # noqa: TRY004
    return cast("dict[str, Any]", payload)


def _close_pending_coroutines(tasks: list[Any]) -> None:
    """Close never-awaited coroutines so abandoned writes cannot leak warnings."""
    for task in tasks:
        close_fn = getattr(task, "close", None)
        if callable(close_fn):
            with contextlib.suppress(Exception):
                close_fn()


async def gather_store_puts_in_chunks(
    tasks: list[Any],
    *,
    chunk_size: int = 4,
    sleep_s: float = 0.01,
) -> None:
    """
    Await store.aput coroutines in sequential chunks (embedding provider limits).

    On failure the remaining never-scheduled coroutines are closed before the
    first failure re-raises, so no chunk is left detached or un-awaited.
    CancelledError propagates (never swallowed as a result).
    """
    if not tasks:
        return
    n = len(tasks)
    i = 0
    try:
        for i in range(0, n, chunk_size):
            # A cancelled gather cleans up its own chunk.
            await _run_chunk(tasks[i : i + chunk_size])
            # A cancel that lands here, between chunks, must still close
            # the chunks never scheduled (the except below covers it).
            await asyncio.sleep(sleep_s)
    except BaseException:
        _close_pending_coroutines(tasks[i + chunk_size :])
        raise


async def _run_chunk(chunk: list[Any]) -> None:
    """Await one chunk together and re-raise its first failure."""
    results = await asyncio.gather(*chunk, return_exceptions=True)
    failure = next((r for r in results if isinstance(r, BaseException)), None)
    if failure is not None:
        raise failure
