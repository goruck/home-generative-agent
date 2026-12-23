"""
Anthropic chat model whose SDK client is built once, off the event loop.

``ChatAnthropic`` builds its ``anthropic.AsyncClient`` lazily in a
``cached_property`` on first use. The provider is wrapped in
``configurable_fields`` so the chat, vision and summarization models can each
select their own model name and sampling parameters, and
``RunnableConfigurableFields._prepare`` honours those by constructing a *fresh*
``ChatAnthropic`` through ``__init__`` on every call. A ``cached_property``
lives in the instance ``__dict__`` and is not a model field, so it never
carries across: every request constructed a new SDK client on the calling
thread, i.e. inside the event loop.

Since anthropic 0.98 the client constructor auto-discovers credentials on disk
(``~/.config/anthropic/active_config``) so it can warn when an environment
variable shadows them. That is blocking file I/O. Home Assistant's loop
protection reports it on the first turn after every start and deduplicates the
report per call site, so the log understated how often it happened: it was
every turn (issues #587 and #618).

``_prepare`` copies every *declared* model field into the fresh instance, so
this subclass declares the client as one. Setup builds it once in an executor
through :func:`async_prime_async_client`; every per-request copy then inherits
the built client and touches neither the disk nor the SSL context. The copy
also inherits the client parameters the client was built from and compares
them with its own before reusing it, so a copy that somehow differs in API
key, base URL, timeout, retries, headers or proxy builds its own client the
way the base class would instead of silently talking to the wrong endpoint.
Today that cannot happen: only model, temperature, thinking, max_tokens and
reasoning_effort are configurable, and a credential change reloads the
entry. The client dies with the provider on unload, so a rotated key is not
retained.

The fields are typed ``Any`` on purpose. ``anthropic`` is imported only for
type checking, and a pydantic field annotated with an unresolvable name fails
at class creation, which happens when ``__init__`` imports this module,
outside the per-provider try/except. That would take down the whole
integration rather than one provider.

Only the async client is shared. The integration never calls the sync client
(token counting is approximated locally), so priming it would spend a second
SSL context load at startup for a path that is never taken. A primed model
cannot be deep-copied (the httpx client holds a lock); nothing in the
integration deep-copies models, and the base class has the same property
after its first request.

The subclass also adapts requests to the API version the installed SDK sends
(issue #929). ``anthropic>=2`` sends ``anthropic-version: 2026-10-21``, which
rejects ``temperature``, ``top_p`` and ``top_k`` ("Extra inputs are not
permitted"). Under that SDK they are dropped from every instance, so neither
the payload nor langchain-anthropic's per-model checks see them; older SDKs
send ``2023-06-01`` and keep them, except for Claude Opus 4.7 and later,
which reject them on any API version (#932). ``max_tokens`` is not left to
langchain-anthropic's default, the output limit of the model the provider was
*built* with, which every per-request copy inherits whatever model it serves:
a request that does not set it gets ``ANTHROPIC_DEFAULT_MAX_TOKENS``, capped at
the requested model's own limit. Extended thinking sets ``max_tokens``
explicitly and is left alone.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from collections.abc import Mapping
from functools import cache, cached_property
from typing import TYPE_CHECKING, Any

from langchain_anthropic import ChatAnthropic
from pydantic import Field, model_validator

from ..const import ANTHROPIC_DEFAULT_MAX_TOKENS  # noqa: TID252

if TYPE_CHECKING:
    import anthropic
    from homeassistant.core import HomeAssistant
    from langchain_core.language_models import LanguageModelInput

LOGGER = logging.getLogger(__name__)


def _on_event_loop() -> bool:
    """Return True when called from a thread that is running an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


# Sampling parameters API version 2026-10-21 (sent by anthropic>=2) rejects.
SAMPLING_PARAMS_REJECTED_BY_SDK_2 = ("temperature", "top_p", "top_k")
_FIRST_SDK_MAJOR_REJECTING_SAMPLING = 2


@cache
def sdk_rejects_sampling_params() -> bool:
    """
    Return True when the installed SDK talks to an API that rejects sampling.

    ``anthropic`` 0.x and 1.x send ``anthropic-version: 2023-06-01``, which
    accepts ``temperature``/``top_p``/``top_k``; 2.x sends ``2026-10-21``,
    which does not. The SDK's version string is read rather than its private
    ``_constants`` module; an unreadable version keeps the parameters, as the
    older SDKs need them.
    """
    try:
        import anthropic  # noqa: PLC0415
    except ImportError:
        return False
    match = re.match(r"\D*(\d+)", str(getattr(anthropic, "__version__", "")))
    return (
        match is not None and int(match.group(1)) >= _FIRST_SDK_MAJOR_REJECTING_SAMPLING
    )


# Claude Opus 4.7 and later, and every Claude 5 or later model: extended
# thinking with `budget_tokens` and the sampling parameters are rejected on
# any API version; they take adaptive thinking and an effort level (#932).
# A version part is one digit, or two not starting with 0 and not followed by
# another digit: a dated id's eight-digit suffix (claude-opus-4-20250514) is
# not a version.
_ADAPTIVE_ONLY_MODEL_RE = re.compile(
    r"claude-(?:opus-4-(?:[7-9]|[1-9]\d)|(?:opus|sonnet|haiku|fable)-(?:[5-9]|[1-9]\d))"
    r"(?![\d.])"
)


def model_is_adaptive_only(model: object) -> bool:
    """Return True for a Claude model that only takes adaptive thinking (#932)."""
    return bool(_ADAPTIVE_ONLY_MODEL_RE.search(str(model or "").lower()))


# Claude 5 and later think adaptively when a request has no `thinking` field;
# Claude 4.x does not think then (thinking configuration reference, checked
# 2026-12-22, #1109).
_THINKS_BY_DEFAULT_MODEL_RE = re.compile(
    r"claude-(?:opus|sonnet|haiku|fable|mythos)-(?:[5-9]|[1-9]\d)(?![\d.])"
)
# Of those, the ones that accept `thinking: {"type": "disabled"}` (at `high`
# effort or below, which is all the integration sends). Every other Claude 5
# model answers it with a 400, so an unknown later model is assumed not to.
_THINKING_OFF_MODEL_RE = re.compile(r"claude-(?:haiku-5-5|opus-5|sonnet-5)(?![\d.-])")
THINKING_DISABLED: dict[str, str] = {"type": "disabled"}


def model_thinks_by_default(model: object) -> bool:
    """Return True for a Claude model that thinks when no thinking is sent."""
    return bool(_THINKS_BY_DEFAULT_MODEL_RE.search(str(model or "").lower()))


def model_can_turn_thinking_off(model: object) -> bool:
    """
    Return True when thinking can be off for ``model``.

    Claude 4.x is off by default; of the Claude 5 models only Haiku 5.5,
    Opus 5 and Sonnet 5 accept ``"disabled"``.
    """
    name = str(model or "").lower()
    if not model_thinks_by_default(name):
        return True
    return bool(_THINKING_OFF_MODEL_RE.search(name))


# The least a Claude 5 model that cannot stop thinking will do: the API's own
# answer to `thinking: disabled` on Sonnet 5.6 is "use adaptive and set
# output_config.effort to low" (checked 2026-12-22, #1109).
THINKING_LEAST_EFFORT = "low"


def thinking_off_configurable(model: object) -> dict[str, Any]:
    """
    Return the configurable entries that keep ``model`` from thinking.

    Empty for Claude 4.x, which does not think unless asked. Haiku 5.5, Opus 5
    and Sonnet 5 get ``thinking: disabled``, so a Sentinel, camera or summary
    call on them is as quick as it was on Claude 4.x. Every other Claude 5
    model refuses that with a 400 and gets the lowest effort instead, so it
    thinks as little as it can.
    """
    if not model_thinks_by_default(model):
        return {}
    if model_can_turn_thinking_off(model):
        return {"thinking": dict(THINKING_DISABLED)}
    return {"reasoning_effort": THINKING_LEAST_EFFORT}


def default_max_tokens(model: str) -> int:
    """Return ``max_tokens`` for a request to ``model`` that does not set it."""
    try:
        from langchain_anthropic.chat_models import (  # noqa: PLC0415
            _get_default_model_profile,  # pyright: ignore[reportPrivateUsage]
        )

        limit = _get_default_model_profile(model).get("max_output_tokens")
    except (ImportError, AttributeError, TypeError) as exc:
        LOGGER.debug("No langchain-anthropic model profile for %s: %r", model, exc)
        limit = None
    if isinstance(limit, int) and limit > 0:
        return min(limit, ANTHROPIC_DEFAULT_MAX_TOKENS)
    LOGGER.debug(
        "No usable max_output_tokens for %s (%r); using %d",
        model,
        limit,
        ANTHROPIC_DEFAULT_MAX_TOKENS,
    )
    return ANTHROPIC_DEFAULT_MAX_TOKENS


class SharedClientChatAnthropic(ChatAnthropic):
    """``ChatAnthropic`` that shares its async SDK client across per-request copies."""

    shared_async_client: Any = Field(default=None, exclude=True, repr=False)
    """The primed ``anthropic.AsyncClient``; copied into every per-request instance."""

    shared_client_params: Any = Field(default=None, exclude=True, repr=False)
    """The client parameters ``shared_async_client`` was built from."""

    @model_validator(mode="before")
    @classmethod
    def set_default_max_tokens(cls, values: Any) -> Any:
        """
        Leave an unset ``max_tokens`` unset (overrides the base validator).

        The base class fills it from the profile of the model this instance
        is built with, and ``configurable_fields`` copies that value into
        every per-request instance, whichever model it serves.
        ``_get_request_payload`` sizes it for the requested model instead.
        """
        return values

    @model_validator(mode="before")
    @classmethod
    def _drop_sampling_params_rejected_by_api(cls, values: Any) -> Any:
        """
        Drop sampling parameters the API rejects (#929, #932).

        Under SDK 2 for every model; for Opus 4.7 and later on any SDK, and
        before validation, since langchain-anthropic's own per-model checks
        refuse some of them outright.
        """
        if not isinstance(values, dict):
            return values
        model = values.get("model") or values.get("model_name")
        if not sdk_rejects_sampling_params() and not model_is_adaptive_only(model):
            return values
        return {
            k: v
            for k, v in values.items()
            if k not in SAMPLING_PARAMS_REJECTED_BY_SDK_2
        }

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if payload.get("max_tokens") is None:
            payload["max_tokens"] = default_max_tokens(str(payload.get("model", "")))
        if sdk_rejects_sampling_params() or model_is_adaptive_only(
            payload.get("model")
        ):
            # Call-time kwargs or model_kwargs bypass the field validator, and
            # langchain-anthropic moves the parameters into extra_body for
            # SDKs whose create() no longer names them. Opus 4.7 and later
            # reject them on any API version, older SDKs included (#932).
            for name in SAMPLING_PARAMS_REJECTED_BY_SDK_2:
                payload.pop(name, None)
            extra_body = payload.get("extra_body")
            if isinstance(extra_body, Mapping):
                kept = {
                    k: v
                    for k, v in extra_body.items()
                    if k not in SAMPLING_PARAMS_REJECTED_BY_SDK_2
                }
                if kept:
                    payload["extra_body"] = kept
                else:
                    payload.pop("extra_body")
        return payload

    def _shared_client_params(self) -> dict[str, Any]:
        """Return everything the base class feeds into the SDK client constructor."""
        return {**self._client_params, "anthropic_proxy": self.anthropic_proxy}

    @cached_property
    def _async_client(self) -> anthropic.AsyncClient:
        try:
            params = self._shared_client_params()
            if (
                self.shared_async_client is not None
                and self.shared_client_params == params
            ):
                return self.shared_async_client
            client = super()._async_client
        except AttributeError as exc:
            # pydantic's __getattr__ turns an AttributeError raised inside a
            # property into "no attribute '_async_client'", hiding the real
            # cause (typically an SDK or langchain-anthropic release renaming
            # something this module reaches into). Keep the whole chain.
            causes: list[str] = []
            cur: BaseException | None = exc
            while cur is not None:
                causes.append(str(cur))
                cur = cur.__cause__ or cur.__context__
            msg = "Anthropic client construction failed: " + " <- ".join(causes)
            raise RuntimeError(msg) from exc
        if _on_event_loop():
            LOGGER.warning(
                "Built an Anthropic SDK client on the event loop; setup did not "
                "prime it (client parameters changed or priming failed)"
            )
        else:
            LOGGER.debug(
                "Built the Anthropic SDK client on thread %s",
                threading.current_thread().name,
            )
        self.shared_async_client = client
        self.shared_client_params = params
        return client


async def async_prime_async_client(
    hass: HomeAssistant, model: SharedClientChatAnthropic
) -> None:
    """
    Build ``model``'s SDK client in an executor so no request has to.

    Also computes the SDK's platform headers there: the SDK resolves them on
    the first request per process by reading ``/etc/os-release`` and probing
    the interpreter, both blocking, and memoises the result process-wide.
    """

    def _build() -> None:
        model._async_client.platform_headers()  # noqa: SLF001

    await hass.async_add_executor_job(_build)
