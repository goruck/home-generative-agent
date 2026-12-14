"""Helper utilities for Home Generative Agent tool conversion and normalization."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import logging
import re
import unicodedata
import weakref
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import partial
from types import ModuleType
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

import homeassistant.util.dt as dt_util
import voluptuous as vol
from homeassistant.const import CONF_LLM_HASS_API, MAJOR_VERSION, MINOR_VERSION
from homeassistant.helpers import intent, llm
from homeassistant.util import ulid
from pydantic import PydanticInvalidForJsonSchema

from custom_components.home_generative_agent.const import (
    ACTUATION_LANGCHAIN_TOOLS,
    ACTUATION_TOOL_PREFIXES,
    CONF_CRITICAL_ACTION_PIN_ENABLED,
    CONF_CRITICAL_ACTION_PIN_HASH,
    CONF_CRITICAL_ACTION_PIN_SALT,
    CONF_CRITICAL_ACTIONS,
    CONF_TOOL_EXCLUSIONS,
    CONF_TOOL_INCLUSIONS,
    CRITICAL_PIN_MAX_LEN,
    CRITICAL_PIN_MIN_LEN,
    RECOMMENDED_CRITICAL_ACTIONS,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from homeassistant.core import HomeAssistant, State

LOGGER = logging.getLogger(__name__)


def _resolve_converter() -> tuple[Any, Any]:
    """
    Return the (converter, deferral sentinel) pair matching the running core.

    Home Assistant 2026.9 swapped voluptuous for probatio and
    voluptuous-openapi for probatio's ``to_openapi``, aliasing probatio under
    the ``voluptuous`` name (``install_as_voluptuous()`` in
    ``homeassistant/__init__.py``) for everything that still imports
    voluptuous — ``vol`` here included. The converter has to match the
    library the schemas actually come from, since neither one renders the
    other's ``Schema``. Core's ``llm`` helper imports exactly the pair the
    running core was built against (``convert`` + ``UNSUPPORTED`` from
    voluptuous-openapi on <= 2026.8; ``to_openapi`` + ``UNSUPPORTED`` from
    probatio on 2026.9; a bare ``import probatio`` from 2026.10), so prefer
    those — they cannot diverge from core by construction, where sniffing
    ``vol.Schema.__module__`` breaks the day probatio stamps a
    voluptuous-compatible ``__module__`` on its shim. The sniff survives only
    as a fallback for a core that exposes neither. Neither library is
    declared in our manifest on purpose: core installs exactly the one it
    uses.
    """
    core_convert = getattr(llm, "to_openapi", None) or getattr(llm, "convert", None)
    core_unsupported = getattr(llm, "UNSUPPORTED", None)
    if core_convert is not None and core_unsupported is not None:
        return core_convert, core_unsupported
    core_probatio = getattr(llm, "probatio", None)
    if isinstance(core_probatio, ModuleType):
        return core_probatio.to_openapi, core_probatio.UNSUPPORTED
    if vol.Schema.__module__.startswith("probatio"):
        module = importlib.import_module("probatio")
        return module.to_openapi, module.UNSUPPORTED
    module = importlib.import_module("voluptuous_openapi")
    return module.convert, module.UNSUPPORTED


convert, UNSUPPORTED = _resolve_converter()


def _collect_unsupported_sentinels() -> tuple[Any, ...]:
    """
    Return every deferral sentinel a serializer might hand back.

    ``UNSUPPORTED`` above is core's own, but ``APIInstance.custom_serializer``
    is a public field a third-party ``llm.API`` can set with a serializer
    built against the sibling library — pip does not uninstall
    voluptuous-openapi when a core upgrade brings probatio — and sentinels
    compare by identity, so a foreign one would read "I cannot render this"
    as a rendered schema. Accept the sentinel of every importable converter
    library; what we hand back stays ours, so the converter in use always
    recognises it.
    """
    sentinels: list[Any] = [UNSUPPORTED]
    for module_name in ("voluptuous_openapi", "probatio"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        sentinel = getattr(module, "UNSUPPORTED", None)
        if sentinel is not None and all(sentinel is not seen for seen in sentinels):
            sentinels.append(sentinel)
    return tuple(sentinels)


_UNSUPPORTED_SENTINELS: tuple[Any, ...] = _collect_unsupported_sentinels()


def _is_unsupported(value: Any) -> bool:
    """Return True if a serializer deferred rather than returning a schema."""
    return any(value is sentinel for sentinel in _UNSUPPORTED_SENTINELS)


class ToolCallData(NamedTuple):
    """The JSON data of an HA tool call and whether the tool reported an error."""

    data: Any
    error: bool


def tool_call_data(result: Any) -> ToolCallData:
    """
    Return the JSON data of an ``APIInstance.async_call_tool`` result.

    Home Assistant 2026.10 wraps the data in ``llm.ToolResult(data, error)``;
    earlier versions return the data itself. ``llm.ToolResult`` does not exist
    before 2026.10, so look it up rather than import it.
    """
    tool_result_cls = getattr(llm, "ToolResult", None)
    if tool_result_cls is not None and isinstance(result, tool_result_cls):
        return ToolCallData(result.data, bool(getattr(result, "error", False)))
    return ToolCallData(result, error=False)


def chat_log_tool_result(data: Any, *, error: bool = False) -> dict[str, Any]:
    """
    Return the tool result keyword for HA's chat log on this HA version.

    Home Assistant 2026.10 replaced ``ToolResultContent.tool_result`` with
    ``result: llm.ToolResult``: the old keyword is a TypeError on the content
    class and a deprecated delta key. Earlier versions have no
    ``llm.ToolResult`` and take ``tool_result``.
    """
    tool_result_cls = getattr(llm, "ToolResult", None)
    if tool_result_cls is None:
        return {"tool_result": data}
    return {"result": tool_result_cls(data=data, error=error)}


def active_llm_api_ids(options: Mapping[str, Any]) -> list[str]:
    """
    Return the LLM API ids to expose, defaulting to Assist when unset.

    Single definition on purpose.  The options flow refuses an empty
    selection, and the v6.2 migration writes the Assist default where an older
    flow had deleted the key or stored ``[]`` (issue #949), so after setup the
    key is present and non-empty unless a programmatic options update wrote
    otherwise.  An absent key still means "the recommended default",
    not "no APIs at all", and every reader must apply that same default,
    because they are not independent: ``conversation.py`` derives
    ``ConversationEntityFeature.CONTROL`` from this, and Home Assistant reads
    that feature flag to decide whether its built-in intent handler may take
    control commands *before* the agent ever sees them
    (``assist_pipeline/pipeline.py`` installs a local-intent allowlist only for
    agents that advertise CONTROL).  A reader that treats the absent key as
    "no APIs" therefore drops the flag and silently routes lock/unlock around
    the critical-action PIN while the rest of the integration still runs the
    Assist API.
    """
    if CONF_LLM_HASS_API not in options:
        return [llm.LLM_API_ASSIST]
    return normalize_llm_api_value(options[CONF_LLM_HASS_API])


def normalize_llm_api_value(raw: Any) -> list[str]:
    """
    Normalize a stored ``CONF_LLM_HASS_API`` value to a list of id strings.

    Storage has carried several shapes over the integration's life: a list of
    ids, a pre-v6 bare string, and — via programmatic options updates that
    bypass the form schema — ``None``, ``""``, or lists holding non-string
    elements.  Iterating or set-testing those degenerate shapes crashes both
    the options-form build and ``active_llm_api_ids`` at runtime (issue #568's
    failure class), so every reader funnels through this one normalizer:
    strings wrap to a single-element list, everything non-list collapses to
    ``[]``, and non-string or empty elements are dropped.
    """
    if isinstance(raw, str):
        return [raw] if raw else []
    if not isinstance(raw, list):
        return []
    return [api_id for api_id in raw if isinstance(api_id, str) and api_id]


def llm_api_requires_admin(api: llm.API) -> bool:
    """
    Return whether only an admin's turn can load ``api`` (#918).

    Home Assistant 2026.11 added such an API, "Home Assistant"
    (``homeassistant``): it manages Home Assistant itself (logs, config
    entries, any action) and is not bounded by entity exposure. Home
    Assistant refuses to load it for a turn with no user, such as a voice
    satellite's, or with a user who is not an admin. ``requires_admin`` does
    not exist before 2026.11, hence the default.
    """
    return getattr(api, "requires_admin", False) is True


def admin_only_selection(hass: HomeAssistant, selected: list[str]) -> list[llm.API]:
    """
    Return the selected APIs when every one is registered and admin-only.

    Such a selection loads nothing for a voice satellite or a user who is not
    an admin, so those conversations fail with "No LLM APIs could be loaded".
    Empty otherwise: when the selection is empty, when any selected API loads
    for everyone, or when any selected id is not registered (often a
    transient MCP outage, kept on purpose, #568). The Options form refuses
    such a selection (#998) and setup raises a repair issue for a stored one
    (#1037), both through this one rule.
    """
    if not selected:
        return []
    registered = {api.id: api for api in llm.async_get_apis(hass)}
    apis = [registered.get(api_id) for api_id in selected]
    if any(api is None or not llm_api_requires_admin(api) for api in apis):
        return []
    return [api for api in apis if api is not None]


def normalize_tool_exclusions(raw: Any) -> dict[str, list[str]]:
    """
    Normalize a stored ``CONF_TOOL_EXCLUSIONS`` value to ``{api_id: [name]}``.

    Mirrors ``normalize_llm_api_value``'s contract: every reader funnels through
    one normalizer so a degenerate shape written by a programmatic options
    update (``None``, a bare string, non-string elements) can never crash the
    options-form build or the per-turn tool filter.  API ids mapping to no
    surviving names are dropped, because "present with an empty list" and
    "absent" mean the same thing — expose every tool of that API — and keeping
    both spellings would invite readers to disagree about which is which.
    """
    return normalize_api_tool_map(raw)


def normalize_tool_inclusions(raw: Any) -> dict[str, list[str]]:
    """
    Normalize a stored ``CONF_TOOL_INCLUSIONS`` value to ``{api_id: [name]}``.

    Same contract and same shape as ``normalize_tool_exclusions`` — the two
    options are mirror images (subtractive vs. additive), and here too an api
    id mapping to no surviving names means the same thing as an absent one:
    nothing extra is force-bound for that API.
    """
    return normalize_api_tool_map(raw)


def normalize_api_tool_map(raw: Any) -> dict[str, list[str]]:
    """Normalize an ``{api_id: [tool_name]}`` option value; see the wrappers."""
    if not isinstance(raw, dict):
        return {}
    normalized: dict[str, list[str]] = {}
    for api_id, raw_names in raw.items():
        if not isinstance(api_id, str) or not api_id:
            continue
        names = [raw_names] if isinstance(raw_names, str) else raw_names
        if not isinstance(names, list):
            continue
        cleaned = sorted({n for n in names if isinstance(n, str) and n})
        if cleaned:
            normalized[api_id] = cleaned
    return normalized


def api_id_is_form_representable(api_id: str) -> bool:
    """
    Return whether an API id can round-trip through the options form.

    The picker flattens exclusions to ``api_id::tool_name`` values and regroups
    them by splitting on the FIRST separator, so an id containing the separator
    does not survive: ``{"a::b": ["t"]}`` comes back as ``{"a": ["b::t"]}``, an
    exclusion matching nothing.

    This is deliberately **not** enforced inside ``normalize_tool_exclusions``.
    That normalizer is shared by the options form and the per-turn runtime
    filter, and the two want opposite things: the form must refuse to *offer*
    an exclusion it cannot store faithfully, while the runtime must keep
    *honouring* one that is already stored. Refusing in the shared path means a
    stored exclusion for such an id stops being enforced — the tools silently
    go live again — and is then erased from storage by the next unrelated save.
    Fail-open on a security control, so: refuse at the form boundary only.
    """
    return TOOL_KEY_SEP not in api_id


def tool_exclusions(options: Mapping[str, Any]) -> dict[str, set[str]]:
    """
    Return the configured per-API excluded tool names as lookup sets.

    Sets, not the sorted lists ``normalize_tool_exclusions`` returns, because
    this is the per-turn runtime path: ``filter_excluded_tools`` membership-
    tests every tool of every loaded API against them.  Storage and the options
    form want the list form instead — it is what round-trips through JSON and
    what gives the picker a stable order — so the two shapes are deliberate,
    not redundant.  Take this one when you are filtering, that one when you are
    reading or writing the stored value.
    """
    raw = options.get(CONF_TOOL_EXCLUSIONS)
    return {
        api_id: set(names) for api_id, names in normalize_tool_exclusions(raw).items()
    }


def tool_inclusions(options: Mapping[str, Any]) -> list[tuple[str, str]]:
    """
    Return the configured always-included tools as sorted (api_id, name) pairs.

    Pairs, not the ``{api_id: [name]}`` map storage holds, because the runtime
    consumer (the always-included step in ``_retrieve_tools``) iterates them to
    fetch each tool individually — and sorted so the append order, and with it
    the bound tool order, is stable across turns rather than dict-insertion
    dependent.
    """
    raw = options.get(CONF_TOOL_INCLUSIONS)
    return sorted(
        (api_id, name)
        for api_id, names in normalize_tool_inclusions(raw).items()
        for name in names
    )


def is_tool_excluded(tool_name: str, excluded_names: Collection[str]) -> bool:
    """
    Return True when a live tool matches the user's stored exclusion list.

    Exact match first. A stored name that carries no ``__`` is a *legacy* entry
    -- saved before HA 2026.9 moved the built-in tools to ``<domain>__<Name>``
    -- and is additionally matched against the live tool's base name, so an
    exclusion of ``HassTurnOff`` keeps excluding the tool now published as
    ``intent__HassTurnOff``. Without this the deny-list silently stopped
    matching on upgrade: the tool the user switched off came back, while the
    picker still showed it as excluded.

    Deliberately asymmetric. A stored name that ALREADY carries a namespace is
    matched exactly and never stripped, because stripping it would quietly
    widen one specific exclusion (``intent__HassTurnOff``) to every same-suffix
    tool. Widening only bare legacy entries can over-match in the other
    direction -- one bare ``HassTurnOn`` would cover several namespaced tools
    if HA ever published more than one -- and for a deny-list that is the
    correct way to be wrong. (On HA 2026.9 it cannot happen: only
    ``components/intent/llm.py`` registers HassTurnOn/HassTurnOff, there is no
    ``lock/llm.py``, and ``light/llm.py`` exposes only HassLightSet.)
    """
    if tool_name in excluded_names:
        return True
    base = base_tool_name(tool_name)
    if base == tool_name:
        # Nothing was stripped, so the exact test above was the whole question.
        return False
    return any(
        base == name for name in excluded_names if TOOL_NAMESPACE_SEP not in name
    )


def filter_excluded_tools(
    api_id: str,
    api: llm.APIInstance,
    excluded: Mapping[str, set[str]],
) -> tuple[llm.APIInstance, list[str]]:
    """
    Return an APIInstance exposing only the tools the user has not excluded.

    Returns the (possibly unchanged) instance and the names actually dropped.

    A *copy* is returned rather than an in-place edit of ``api.tools``: Home
    Assistant's MCP integration hands every ``APIInstance`` the very same
    coordinator-owned list object (``tools=self.coordinator.data``), so mutating
    it would strip the excluded tools from every other consumer of that server
    in the whole instance — and keep them stripped until the coordinator's next
    30-minute refresh.

    Filtering here, on the instance the conversation entity loads, is the single
    enforcement point: tool binding, the RAG fallback set, the live-tool filter
    and ``APIInstance.async_call_tool`` all read ``.tools``, so an excluded tool
    is not merely hidden from the model — a hallucinated call to it is rejected
    deterministically with ``Tool "x" not found``.
    """
    names = excluded.get(api_id)
    if not names:
        return api, []
    # `.tools` is None for an MCP API whose coordinator has not completed its
    # first refresh (HA builds the instance with `tools=self.coordinator.data`),
    # and a third-party API may pass None freely. The options form already
    # guards this with `instance.tools or []`; unguarded here it raises
    # TypeError on the per-turn path, outside the caller's
    # `except HomeAssistantError`, and kills every conversation turn until the
    # coordinator recovers.
    tools = list(api.tools or [])
    # `tool.name` is remote data and is not guaranteed to be a string, let alone
    # a hashable one. An unguarded `tool.name not in names` raises TypeError on
    # a list/dict name, and this runs on the per-turn path *outside* the
    # `except HomeAssistantError` in `_async_init_llm_apis` -- so an unguarded
    # comprehension turns one malformed descriptor into every conversation turn
    # failing, for as long as that server advertises it. A non-str name can
    # never equal an excluded name, so treating it as "keep" is also correct,
    # not merely safe. Guarding here rather than wrapping the call in the caller
    # is deliberate: a try/except around a security control fails *open*.
    live_names = [
        tool.name for tool in tools if isinstance(getattr(tool, "name", None), str)
    ]
    kept = [
        tool
        for tool in tools
        if not (
            isinstance(getattr(tool, "name", None), str)
            and is_tool_excluded(tool.name, names)
        )
    ]
    if len(kept) == len(tools):
        return api, []
    # Report the LIVE names that were dropped, not the stored spellings: after
    # HA's rename the two differ, and the live name is what the operator sees
    # everywhere else in the log.
    dropped = sorted(n for n in live_names if is_tool_excluded(n, names))
    # replace() rather than the constructor so a field added to APIInstance by a
    # future Home Assistant release is carried over instead of silently reset.
    return replace(api, tools=kept), dropped


def safe_convert(
    schema: Any, custom_serializer: Callable[[Any], Any] | None = None
) -> Any:
    """Safely convert a voluptuous schema to OpenAPI, handling unhashable Selectors."""

    def robust_serializer(obj: Any) -> Any:
        """Robustly handle HA types that might be unhashable or need mapping."""
        # 0. Skip basic types that the schema converter handles natively.
        # vol.Schema, dict, and list are unhashable but handled by the library.
        if isinstance(obj, (vol.Schema, dict, list)):
            return UNSUPPORTED

        # 1. First, call the original custom serializer if it exists
        if custom_serializer:
            try:
                res = custom_serializer(obj)
                # If external serializer returns non-None/UNSUPPORTED, use it.
                # Some HA serializers might return None for unhandled types.
                if res is not None and not _is_unsupported(res):
                    return res
            except Exception:  # noqa: BLE001, S110
                # Fallback to the robust serializer if custom_serializer fails.
                pass

        # 2. Check for Home Assistant Selectors by looking for 'config'
        # These are often unhashable and require specific extraction.
        config = getattr(obj, "config", obj if isinstance(obj, dict) else {})
        if isinstance(config, dict) and "options" in config:
            # Extract options into an Enum for SelectSelector
            raw_options = config.get("options")
            if isinstance(raw_options, list):
                options = [
                    opt.get("value", opt) if isinstance(opt, dict) else opt
                    for opt in raw_options
                ]
                return {"type": "string", "enum": options}

        # 3. Handle other selectors that have a config but aren't SelectSelector
        if hasattr(obj, "config") or (isinstance(obj, dict) and "selector" in obj):
            return {"type": "string"}

        # 4. General unhashable safety net to prevent a converter crash
        try:
            hash(obj)
        except TypeError:
            return {"type": "string"}

        return UNSUPPORTED

    return convert(schema, custom_serializer=robust_serializer)


class ConfigurableData(TypedDict, total=False):
    """Typed view of the configurable payload passed through tools."""

    options: Mapping[str, Any]
    pending_actions: dict[str, dict[str, Any]]
    hass: HomeAssistant
    user_id: str
    # False on a turn whose memories are the shared "robot" namespace.
    has_memory_user: bool
    ha_llm_api: Any
    thread_id: str
    # The satellite conversation of a voice's turn, else None (#974).
    voice_conversation: str | None
    # The thread of the voice that spoke, which a PIN-only reply may have left
    # for another voice's: voices are told apart by it (#1001).
    voice_thread: str | None
    # The user a reply that follows a voice's PIN prompt is checked as.
    pin_owner: str | None
    # The user's message for this turn. A PIN confirmation is accepted only
    # when the PIN is in it, and runs at most one action.
    pin_reply: PinReply


@dataclass(slots=True)
class PinReply:
    """The user's message for one conversation turn, as a PIN source."""

    # The message can hold the PIN, so keep it out of reprs and logs.
    text: str = field(repr=False)
    # Set when a PIN from this message fails the check (one message is one
    # attempt) or its action is claimed to run (one message runs one action).
    # A correct PIN whose action cannot start, such as with no HA LLM API,
    # leaves it unset, so the user's reply can still be used once it can.
    spent: bool = False
    # Set once a refused PIN has been checked for the diagnostic warning, so
    # the hash runs at most once per message.
    refusal_checked: bool = False
    # Identifies this turn: a pending action records the turn that created it
    # and the one turn whose message may answer its PIN prompt.
    turn_id: str = field(default_factory=ulid.ulid_now)
    # The action this message's PIN was accepted for, as
    # `describe_pending_action` names it, so the reply can say what happened
    # in words the model did not choose, and how it ended (`outcome`).
    confirmed: str = ""
    outcome: str = ""
    # For PIN_OUTCOME_PARTIAL: how many targets Home Assistant reported
    # failed, and those it named reliably, for the fixed line (#948).
    failed_count: int = 0
    failed_targets: tuple[str, ...] = ()
    # Why `register_pending_action` refused this turn's protected request
    # (a PIN_REFUSED_* value, "" when none was), so the tool result and the
    # reply's fixed line say so without working it out again.
    refusal: str = ""
    # For PIN_REFUSED_OTHER_VOICE: the satellite conversation, and the id of
    # the prompt that refused it. The fixed line names the prompt a PIN said
    # next would follow when the line is delivered, which may by then be
    # another one (#1001).
    waiting_conversation: str | None = None
    waiting_action_id: str | None = None

    @property
    def other_voice_waiting(self) -> bool:
        """Return True when another voice's live prompt refused the request."""
        return self.refusal == PIN_REFUSED_OTHER_VOICE

    @property
    def refused_for_a_prompt(self) -> bool:
        """
        Return True when another prompt refused the request, so a line names it.

        Another voice's, or one another turn is still handling: either way the
        PIN said next would go to that one, so the reply says so in fixed
        words and ends on them (#1001).
        """
        return self.refusal in {PIN_REFUSED_OTHER_VOICE, PIN_REFUSED_IN_PROGRESS}


# Why a protected request was not held, for `PinReply.refusal`.
# Another voice's prompt in the satellite conversation is still live (#974).
PIN_REFUSED_OTHER_VOICE = "other_voice"
# The prompt it would replace is locked out after MAX_PIN_ATTEMPTS wrong PINs.
PIN_REFUSED_LOCKED = "locked"
# The turn already holds another request.
PIN_REFUSED_ONE_AT_A_TIME = "one_at_a_time"
# The prompt it would replace belongs to another turn still in progress: its
# line is on its way, or a PIN reply for it is being handled (#1001).
PIN_REFUSED_IN_PROGRESS = "in_progress"

# How a PIN-confirmed action ended, for `PinReply.outcome`.
PIN_OUTCOME_DONE = "done"
PIN_OUTCOME_FAILED = "failed"
# An error or timeout after the claim: the device may have acted.
PIN_OUTCOME_UNKNOWN = "unknown"
# Some targets acted and Home Assistant reported the rest failed (#948).
PIN_OUTCOME_PARTIAL = "partial"

# `parse_tool_response`'s status for a call that acted on some targets only.
TOOL_STATUS_PARTIAL = "partial"


# How long a pending PIN confirmation stays valid, used by the sweep here and
# by `_load_pending_action` (tools.py) for the one action being confirmed. A
# prompt is normally dropped sooner, by the turn after its last reply turn.
PENDING_ACTION_TTL = timedelta(minutes=10)

# How many of the user's messages may answer one PIN prompt: the first reply,
# plus a retry after a wrong or unreadable PIN or a failed turn.
MAX_PIN_REPLIES = 3

# Hard cap on concurrently pending confirmations, so an unconfirmed challenge
# loop cannot grow the store without bound.
MAX_PENDING_ACTIONS = 16

# Wrong PINs allowed for one pending action, carried over to the same user's
# request that replaces it.
MAX_PIN_ATTEMPTS = 5

# Status of a confirmation refused before the PIN is checked: the message is
# not the reply to the action's PIN prompt, the PIN is not in it, or it was
# already used. The action stays pending for the user's reply.
PIN_AWAITING_USER_REPLY = "awaiting_user_pin"
# Key of such a refusal when the user has not been asked for the PIN yet (the
# message is not the prompt's reply): the turn ends with the fixed prompt, so
# the model is not called again to ask, or to try a PIN of its own.
PIN_REFUSAL_ENDS_TURN = "ends_turn"


def pin_refusal(content: str, tool_name: str | None = None) -> dict[str, Any] | None:
    """
    Return the payload of a confirmation refused before the PIN was checked.

    The message was not the reply to the action's PIN prompt, the PIN was not
    in it, or it was already used (a PIN from it failed, or it confirmed an
    action). None for any other tool reply, and, when the tool's name is
    given, for any tool but `confirm_sensitive_action`: a third-party tool's
    result shaped like the refusal must not steer the turn (review finding,
    2026-10-16). The name is matched exactly, and that holds because of how
    `_call_tools` (graph.py) dispatches: a call named `confirm_sensitive_action`
    always runs our LangChain tool, before any HA LLM API tool is considered,
    so a tool message with exactly that name was written by tools.py. An
    API's tool of the same name is shadowed (one API selected: its names
    arrive bare) or namespaced (several selected).
    """
    if tool_name is not None and tool_name != CONFIRM_TOOL_NAME:
        return None
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if isinstance(data, dict) and data.get("status") == PIN_AWAITING_USER_REPLY:
        return data
    return None


# The LangChain tool that checks the PIN and runs the held action (tools.py).
CONFIRM_TOOL_NAME = "confirm_sensitive_action"


# Spoken digits as speech-to-text may write them: in the languages the PIN
# messages ship in (pin_messages.py), and in Russian, whose speech-to-text
# engines spell numbers out. Czech also without diacritics, except "pet" and
# "tri", which are English words.
_SPOKEN_DIGITS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "nula": "0",
    "jedna": "1",
    "jeden": "1",
    "jedno": "1",
    "dva": "2",
    "dvě": "2",
    "dve": "2",
    "tři": "3",
    "čtyři": "4",
    "ctyri": "4",
    "pět": "5",
    "šest": "6",
    "sest": "6",
    "sedm": "7",
    "osm": "8",
    "devět": "9",
    "devet": "9",
    "ноль": "0",
    "нуль": "0",
    "один": "1",
    "одна": "1",
    "одно": "1",
    "два": "2",
    "две": "2",
    "три": "3",
    "четыре": "4",
    "пять": "5",
    "шесть": "6",
    "семь": "7",
    "восемь": "8",
    "девять": "9",
}
# "Oh" for zero, read as a digit only next to another digit ("one oh four",
# "one two three oh").
_SPOKEN_ZERO = "oh"
# Words that may join digits read out one by one ("1, 2, 3 and 4"; Czech "a",
# Russian "и").
_DIGIT_JOINERS = frozenset({"and", "a", "и"})
# Words that may stand around a PIN said in reply to another voice's prompt
# ("my PIN is 1234", "yes, the PIN code is 1234"; Czech "ano, můj PIN je
# 1234"; Russian "да, мой пин-код 1234"), casefolded. Anything else makes the
# message a request of its own, which still follows the prompt when its number
# is the PIN (the conversation agent checks the hash). English, Czech and
# Russian only.
_PIN_LABEL_WORDS = frozenset(
    {
        "my",
        "pin",
        "is",
        "the",
        "it",
        "s",
        "můj",
        "muj",
        "je",
        "мой",
        "пин",
        "пинкод",
        "это",
        # Fillers and confirmations said around the PIN (#981 review).
        "yes",
        "ok",
        "okay",
        "please",
        "confirm",
        "confirmed",
        "um",
        "uh",
        "ano",
        "prosím",
        "prosim",
        "да",
        "хорошо",
        "пожалуйста",
        "подтверждаю",
        "подтверждения",
    }
)
# Labels only right after "PIN" ("PIN number 1234", "PIN code 1234", Czech
# "PIN kód", Russian "пин-код"): alone, "my number is 5551234" is a phone
# number and "the code is 4321" another code, not a PIN reply.
_PIN_NUMBER_AFTER = frozenset({"pin", "пин"})
_AFTER_PIN_WORDS = frozenset({"number", "code", "kód", "kod", "код"})
# Symbols that make a number something other than a PIN ("$1234", "50%",
# "#1234"). Other punctuation, such as ": , . -", is skipped.
_NOT_PIN_SYMBOLS = frozenset("%\u2030\u2031#@\u2116\u00b0")
# A token of the message: a word or number, a run of whitespace, or one other
# character.
_TOKEN_RE = re.compile(r"\w+|\s+|.", re.DOTALL)
# What may stand between digits read out one by one ("1, 2, 3 and 4",
# "1-2-3-4", "1. 2. 3. 4."). Only whitespace joins longer groups ("12 34").
_DIGIT_SEPARATORS = frozenset(",.-\u2013\u2014")
_DASHES = frozenset("-\u2013\u2014\u2212")
# Between digit groups with spaces around them, these make a range, date or
# time ("555 - 1234", "2026 / 10 / 15", "12 : 34"): never a PIN or part of one.
_RANGE_SEPARATORS = _DASHES | {"/", ":"}
# Units glued to a number make it a measurement ("21°", "1234%"), not a PIN.
_UNIT_MARKS = frozenset("\u00b0%\u2030")
# Joiners inside a compound written with no spaces, such as a time, date,
# decimal, phone number or IP address ("12:34", "2024-10-14", "12,5",
# "555-1234", "1.1.1.1", or an Arabic decimal or thousands mark), which
# is never read as a PIN or split into one.
_COMPOUND_JOINERS = frozenset(".:/,\u066b\u066c") | _DASHES
# Invisible characters speech-to-text or a paste can leave inside a number.
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))


def _ascii_digits(text: str) -> str:
    """
    Return the text in compatibility form (NFKC), with Unicode digits as ASCII.

    NFKC composes Czech digit words typed or transcribed as a letter plus a
    combining mark ("tři") into one word, and folds full-width, circled and
    superscript characters to plain ones, punctuation included (full-width
    "1234.56" is the decimal 1234.56). Arabic-Indic and other decimal digits
    then read as ASCII; invisible joiners are removed, so "1\u200b234" is
    1234.
    """
    return "".join(
        str(unicodedata.decimal(char)) if char.isdecimal() else char
        for char in unicodedata.normalize("NFKC", text).translate(_INVISIBLE)
    )


def _is_number(token: str) -> bool:
    """Return True for a token of ASCII decimal digits only."""
    return token.isascii() and token.isdecimal()


def _compound_end(tokens: list[str], index: int) -> int:
    """Return the index of the last token of the number starting at index."""
    end = index
    while (
        end + 2 < len(tokens)
        and tokens[end + 1] in _COMPOUND_JOINERS
        # A digit first is enough: "1234.56kWh" is one compound.
        and tokens[end + 2][:1].isascii()
        and tokens[end + 2][:1].isdecimal()
    ):
        end += 2
    return end


def _is_digit_list(parts: list[str], joiners: set[str]) -> bool:
    """Return True for digits read out one by one with no spaces ("1,2,3,4")."""
    return joiners <= {",", *_DASHES} and all(
        len(part) == 1 and _is_number(part) for part in parts
    )


def _thousands(parts: list[str], joiners: set[str]) -> str | None:
    """Return the digits of a number with thousands commas ("1,234"), else None."""
    if (
        joiners == {","}
        and all(_is_number(part) for part in parts)
        and len(parts[0]) <= 3  # noqa: PLR2004
        and all(len(part) == 3 for part in parts[1:])  # noqa: PLR2004
    ):
        return "".join(parts)
    return None


def _compound_items(tokens: list[str]) -> list[tuple[str, str, bool]]:
    """Return the items of a number written with no spaces ("1234", "1,2,3,4")."""
    parts, joiners = tokens[::2], tokens[1::2]
    if not joiners:
        return [("digits", parts[0], True)]
    if _is_digit_list(parts, set(joiners)):
        # One digit at a time, so it joins digits around it like "1, 2, 3, 4"
        # does: "1,2,3,4, 5" is one longer number.
        items: list[tuple[str, str, bool]] = [("digits", parts[0], True)]
        for joiner, part in zip(joiners, parts[1:], strict=True):
            items.extend((("sep", joiner, False), ("digits", part, True)))
        return items
    if digits := _thousands(parts, set(joiners)):
        return [("digits", digits, True)]
    return [("compound", "", True)]


def _number_items(text: str) -> list[tuple[str, str, bool]]:
    """
    Split the text into digit items, separators and breaks.

    Each item is (kind, value, numeral): kind "digits" with the digits and
    whether they were written as numerals, "compound" for a time, date,
    decimal or address (no digits of its own), "sep" with the separator, or
    "break" for anything that ends a number.
    """
    tokens = _TOKEN_RE.findall(_ascii_digits(text))
    items: list[tuple[str, str, bool]] = []

    # Whether a digit comes next, past separators, joining words and other
    # "oh"s, for each token: one backward pass, so a long run of "oh"s stays
    # linear.
    digit_next = [False] * (len(tokens) + 1)
    for position in range(len(tokens) - 1, -1, -1):
        following = tokens[position + 1] if position + 1 < len(tokens) else ""
        lowered = following.lower()
        if (
            following.isspace()
            or following in _DIGIT_SEPARATORS
            or lowered in _DIGIT_JOINERS
            or lowered == _SPOKEN_ZERO
        ):
            digit_next[position] = digit_next[position + 1]
        else:
            digit_next[position] = _is_number(following) or lowered in _SPOKEN_DIGITS

    def after_digit() -> bool:
        # Whitespace and separators only between the last digit and here.
        for kind, _, _ in reversed(items):
            if kind != "sep":
                return kind == "digits"
        return False

    index = 0
    while index < len(tokens):
        token = tokens[index]
        lowered = token.lower()
        if _is_number(token):
            end = _compound_end(tokens, index)
            if end + 1 < len(tokens) and tokens[end + 1] in _UNIT_MARKS:
                items.append(("compound", "", True))
                index = end + 2
                continue
            items.extend(_compound_items(tokens[index : end + 1]))
            index = end + 1
            continue
        if lowered in _SPOKEN_DIGITS:
            items.append(("digits", _SPOKEN_DIGITS[lowered], False))
        elif lowered == _SPOKEN_ZERO and (digit_next[index] or after_digit()):
            items.append(("digits", "0", False))
        elif token.isspace():
            items.append(("sep", " ", False))
        elif (
            token in _DIGIT_SEPARATORS
            or token in _RANGE_SEPARATORS
            or lowered in _DIGIT_JOINERS
        ):
            items.append(("sep", lowered, False))
        else:
            # A word, a word joined to digits ("one234", "abc1234"), a digit
            # that is not a decimal digit ("①"), or any other character ends
            # the number.
            items.append(("break", "", False))
        index += 1
    return items


def _joins(
    previous: tuple[str, str, bool], current: tuple[str, str, bool], seps: set[str]
) -> bool:
    """Return True when two digit items separated by seps are one number."""
    if not seps:
        # Whitespace only: "12 34", "one two three four", "555 one two three
        # four" (one longer number, never its last four digits).
        return True
    if seps & _RANGE_SEPARATORS - _DASHES:
        return False
    if len(previous[1]) != 1 or len(current[1]) != 1:
        return False
    # "1. 2. 3. 4." but not "...three four. One door only."
    return "." not in seps or (previous[2] and current[2])


def _number_runs(text: str) -> list[str]:
    """
    Return the digits of each number said in the text, in order.

    A number is written ("1234", "1,234"), said in groups separated by spaces
    ("12 34"), or read out digit by digit with spaces, commas, dashes, ". " or
    "and" between the digits ("1, 2, 3 and 4", "one two three four"). Anything
    else ends it. A compound ("12:34", "12,5", "1.1.1.1", "1234.56kWh", "21°",
    "50%") or a range ("555 - 1234", "2026 / 10 / 15") is not a number at all,
    and neither is a number next to one with only spaces between ("1234
    56.78").
    """
    runs: list[str] = []
    digits = ""
    # Inside a compound or range, whose parts are not numbers of their own.
    in_compound = False
    previous: tuple[str, str, bool] | None = None
    seps: set[str] = set()
    for item in _number_items(text):
        kind, value, _ = item
        if kind == "sep":
            if value != " ":
                seps.add(value)
            continue
        numeric = kind in {"digits", "compound"}
        if numeric and previous is not None:
            if (
                kind == "digits"
                and previous[0] == "digits"
                and _joins(previous, item, seps)
            ):
                if not in_compound:
                    digits += value
                previous, seps = item, set()
                continue
            if seps & _RANGE_SEPARATORS or (
                not seps and "compound" in {kind, previous[0]}
            ):
                digits, in_compound = "", True
                previous, seps = item, set()
                continue
        if digits:
            runs.append(digits)
        in_compound = kind == "compound"
        digits = value if kind == "digits" else ""
        previous = item if numeric else None
        seps = set()
    if digits:
        runs.append(digits)
    return runs


def pin_digits(text: str) -> str | None:
    """
    Return the digits of the one number in the text, else None.

    For the PIN as the model passes it, or a user's message checked for a PIN
    reply to another voice's prompt. Either may be said in words or labelled
    ("one two three four", "PIN 1234"); two numbers give None.
    """
    runs = _number_runs(text)
    return runs[0] if len(runs) == 1 else None


def normalize_pin(pin: str) -> str:
    """
    Return a PIN as entered, folded the way the user's message is read.

    Full-width, circled, superscript and Arabic-Indic digits become ASCII, so
    setup stores the PIN that confirmation hashes.
    """
    return _ascii_digits(pin.strip())


def pin_in_text(pin: str, text: str) -> bool:
    """
    Return True when one number said in the user's message is exactly the PIN.

    The number can be written ("1234", "1,234"), said in groups ("12 34") or
    read out digit by digit, as digits or spoken digit words ("1, 2, 3, 4",
    "one two three four"). The whole number must equal the PIN: a longer
    number that contains it ("12345", "555 1234", "nine one two three four")
    does not count, and neither does a time, date, decimal or address
    ("12:34", "12.34", "1.2.3.4"). A number standing apart from other numbers
    and equal to the PIN always counts, whatever it means to the user ("set
    it to 1234", "$1234").
    """
    if not pin or not text:
        return False
    return _ascii_digits(pin) in _number_runs(text)


class CriticalActionPolicy(NamedTuple):
    """Resolved critical-action PIN policy for a config entry."""

    enabled: bool
    pin_hash: str
    pin_salt: str
    critical_actions: list[dict[str, str]]

    @property
    def enforceable(self) -> bool:
        """Return True when the PIN is enabled *and* actually configured."""
        return self.enabled and bool(self.pin_hash and self.pin_salt)


def resolve_critical_action_policy(options: Mapping[str, Any]) -> CriticalActionPolicy:
    """Resolve the critical-action PIN policy from integration options."""
    pin_hash = options.get(CONF_CRITICAL_ACTION_PIN_HASH) or ""
    pin_salt = options.get(CONF_CRITICAL_ACTION_PIN_SALT) or ""
    return CriticalActionPolicy(
        # Always respect a configured PIN, even if the toggle somehow reads False.
        enabled=bool(
            options.get(CONF_CRITICAL_ACTION_PIN_ENABLED, False)
            or (pin_hash and pin_salt)
        ),
        pin_hash=pin_hash,
        pin_salt=pin_salt,
        # Copy: the default is a module-level list handed to every config
        # entry, so an in-place edit anywhere would corrupt it process-wide.
        # The internal per-entity keys are never taken from stored rules.
        critical_actions=[
            {k: v for k, v in rule.items() if k not in INTERNAL_RULE_KEYS}
            for rule in options.get(CONF_CRITICAL_ACTIONS)
            or RECOMMENDED_CRITICAL_ACTIONS
        ],
    )


def pending_action_expired(action: Mapping[str, Any], now: datetime) -> bool:
    """
    Return True when a pending action is past its TTL or has no usable time.

    A record with no usable timestamp could never expire, so it counts as
    expired; a timezone-naive one cannot be compared with the aware `now`.
    """
    created_at = action.get("created_at")
    if not isinstance(created_at, str):
        return True
    try:
        return now - datetime.fromisoformat(created_at) > PENDING_ACTION_TTL
    except (ValueError, TypeError):
        return True


def _request_key(action: Mapping[str, Any]) -> tuple[Any, Any, Any, Any, Any]:
    """
    Return what makes two pending actions the same request.

    The arguments as they would run (intent normalized, sanitized, names
    casefolded), and the automation without the id add_automation generates
    on every call, so a model re-issuing the request unchanged is recognized.
    """
    tool_name = action.get("tool_name")
    tool_args = action.get("tool_args") or {}
    if isinstance(tool_name, str) and isinstance(tool_args, dict):
        # Without hass: both actions compared were held after normalizing
        # with hass, so their stored arguments already carry the domain.
        # Read as it was held (`args_kind`): an intent script that took
        # over a built-in's name runs its arguments as given.
        kind = action.get("args_kind")
        if (kind == BUILTIN_INTENT) if kind else is_intent_tool(tool_name):
            tool_args = normalize_intent_for_alarm(tool_name, tool_args, None)
            tool_args = sanitize_tool_args(
                normalize_intent_for_lock(tool_name, tool_args, None)
            )
            tool_args = {
                key: value.casefold()
                if key == "name" and isinstance(value, str)
                else value
                for key, value in tool_args.items()
            }
        else:
            # Any other tool runs with its arguments as given: a string and a
            # list `domain`, or two spellings of a name, may run differently
            # (#836 review).
            tool_args = drop_empty_args(tool_args)
    automation = action.get("automation_config")
    if isinstance(automation, dict):
        automation = {key: value for key, value in automation.items() if key != "id"}
    # The kind too: the same arguments run differently once an intent script
    # takes over a built-in intent (#836 review). And the API: the same call
    # sent to another Home Assistant is another request, and a PIN asked for
    # one must not run it on the other (#840 review).
    return (
        tool_name,
        action.get("args_kind"),
        action.get("api_id"),
        tool_args,
        automation,
    )


def _same_request(existing: Mapping[str, Any], action: Mapping[str, Any]) -> bool:
    """Return True when the action re-issues the existing one unchanged."""
    return _request_key(existing) == _request_key(action)


def _reissued_for_owner(
    existing: Mapping[str, Any], action: Mapping[str, Any], pin_owner: str | None
) -> bool:
    """
    Return True when a followed PIN reply repeats the prompt owner's request.

    The turn runs as its speaker, so the action arrives under another user, but
    it is still the owner's request. A different request stays the speaker's.
    """
    return (
        pin_owner is not None
        and existing.get("user") == pin_owner
        and existing.get("user") != action.get("user")
        and _same_request(existing, action)
    )


def _another_voices_prompt(
    existing: Mapping[str, Any], action: Mapping[str, Any], pin_owner: str | None
) -> bool:
    """
    Return True when the existing prompt is another voice's and still live.

    Another voice's means a prompt on another thread of the action's satellite
    conversation, or, on a turn that followed another voice's prompt onto its
    thread, that prompt when this is a different request. A voice is told
    apart by its own thread (``voice_thread``), not its user: every voice with
    no linked person runs as the same user (#1001). The conversation is the
    one the handler names for a voice's turn (``voice_conversation``), not
    read from the thread: an automation may give `conversation.process` an id
    of its own, colons included.

    Live means it can still be answered. A prompt is dropped at the end of the
    turn that leaves it unanswerable (`end_pin_turn`) and when it expires, so
    one still stored is live unless its request is locked out.
    """
    if int(existing.get("attempts", 0) or 0) >= MAX_PIN_ATTEMPTS:
        return False
    conversation = action.get("voice_conversation")
    if (
        conversation is not None
        and existing.get("voice_conversation") == conversation
        and existing.get("thread_id") != action.get("thread_id")
    ):
        return True
    if existing.get("thread_id") != action.get("thread_id") or _same_request(
        existing, action
    ):
        return False
    voice = action.get("voice_thread")
    if voice is None:
        # A request that does not say which voice made it: tell the voices
        # apart by user on a turn that followed a prompt, as before #1001.
        return (
            pin_owner is not None
            and existing.get("user") == pin_owner
            and action.get("user") != pin_owner
        )
    return _voice_of(existing) != voice


def _voice_of(action: Mapping[str, Any]) -> Any:
    """Return the thread of the voice that made the request."""
    return action.get("voice_thread") or action.get("thread_id")


def waiting_voice_prompt(
    pending_actions: Mapping[str, Mapping[str, Any]],
    action: Mapping[str, Any],
    *,
    pin_owner: str | None = None,
) -> str | None:
    """Return the id of another voice's live prompt refusing the action (#974)."""
    now = dt_util.utcnow()
    return next(
        (
            key
            for key, existing in pending_actions.items()
            if not pending_action_expired(existing, now)
            and _another_voices_prompt(existing, action, pin_owner)
        ),
        None,
    )


def _replacement_refused(
    existing: Mapping[str, Any], action: Mapping[str, Any]
) -> str | None:
    """
    Return why the action may not replace the existing prompt, if it may not.

    A locked-out prompt could only be replaced by one carrying its wrong PINs,
    announcing an action no PIN can confirm; and a prompt of another turn
    still in progress must not be cut off (#1001): its line not delivered
    yet, or a PIN reply for it being handled. A turn's end drops or hands
    over what it leaves (`end_pin_turn`), so one still marked is in progress.
    """
    if int(existing.get("attempts", 0) or 0) >= MAX_PIN_ATTEMPTS:
        return PIN_REFUSED_LOCKED
    turn_id = action.get("turn_id")
    reply_turn = existing.get("reply_turn")
    made_by = existing.get("turn_id")
    if (reply_turn and reply_turn != turn_id) or (
        not existing.get("disclosed") and made_by and made_by != turn_id
    ):
        return PIN_REFUSED_IN_PROGRESS
    return None


def _refuse(
    pin_reply: PinReply | None,
    reason: str,
    action: Mapping[str, Any] | None = None,
    waiting_id: str | None = None,
) -> None:
    """
    Record on the turn why its protected request was not held, and by what.

    An empty reason clears it: a request held later in the turn leaves no
    refusal line beside its own prompt.
    """
    if pin_reply is not None:
        pin_reply.refusal = reason
        pin_reply.waiting_action_id = waiting_id
        pin_reply.waiting_conversation = (
            action.get("voice_conversation") if action and waiting_id else None
        )


def _carried_counts(
    pending_actions: Mapping[str, Mapping[str, Any]], replaced: list[str]
) -> dict[str, int]:
    """
    Return the counts a request carries from the prompts it replaces.

    The failed attempts carry over, and so do the PIN checks another voice's
    sentences took (see the conversation agent's _async_turn_thread), so
    repeating the request does not give them a fresh budget. Each is the
    highest of the prompts replaced, so replacing one never lowers it.
    """
    if not replaced:
        return {}
    return {
        name: max(int(pending_actions[key].get(name, 0) or 0) for key in replaced)
        for name in ("attempts", "sentence_checks")
    }


def register_pending_action(
    pending_actions: dict[str, dict[str, Any]],
    action: dict[str, Any],
    *,
    pin_owner: str | None = None,
    pin_reply: PinReply | None = None,
) -> str | None:
    """
    Store a pending PIN-confirmation action and return its action ID.

    Sweeps expired entries and caps the store on every registration, so
    challenges the model abandons are not kept for the life of the entry.

    A conversation has at most one pending action per user, so the user's PIN
    only ever confirms their latest request: with two, the model would choose
    which one the PIN runs. A new request replaces one from an earlier turn,
    keeping its failed attempts so a new request does not reset the limit. A
    second, different request in the same turn is refused (None): the first
    one's prompt is already on its way to the user.

    Re-issuing the same request keeps its prompt, so the model calling the
    tool again in the reply turn is not locked out. Re-issued in the reply
    turn, the request was most likely repeated by the user, who now gets the
    prompt again, so the prompt is also kept for their next message. An
    expired action is dropped first and carries nothing.

    `pin_owner` is the prompt's owner on a turn that followed another voice's
    PIN prompt: the same request re-issued there stays the owner's, so the PIN
    still confirms it and its failed attempts are kept.

    On a satellite that recognizes voices, the conversation has at most one
    prompt across its voices too (#974): a PIN said next is followed to the
    newest prompt in the conversation (`waiting_pin_prompt`), so with two from
    overlapping turns it could confirm the one its speaker did not mean. The
    first request wins: while another voice's prompt is live
    (`waiting_voice_prompt`), a new request is refused (None) and nothing is
    dropped, so a PIN always confirms what its speaker was told, and a reply
    already in progress is never cut off. The refused turn says why in fixed
    words, naming the waiting request (`PinReply.waiting_action_id`).

    Nor is a request held in place of a prompt that is locked out (it could
    only announce an action no PIN can confirm, while no longer blocking
    another voice's), or of one another turn is still handling: its line not
    delivered yet, or its PIN reply in progress (#1001). Each refusal returns
    None and records its reason on `pin_reply` (`PinReply.refusal`). Every
    prompt the request would replace is checked before any is dropped, so a
    refusal leaves the store as it found it.

    The same request re-issued keeps its prompt's id (#1004): a refusal that
    names the prompt by id (`PinReply.waiting_action_id`) still finds it, and
    a model holding the id still confirms the same request.
    """
    now = dt_util.utcnow()
    thread_id = action.get("thread_id")
    carried: dict[str, Any] = {}
    replaced: list[str] = []
    kept_id: str | None = None
    expired = [k for k, a in pending_actions.items() if pending_action_expired(a, now)]
    for key in expired:
        pending_actions.pop(key, None)
    waiting = waiting_voice_prompt(pending_actions, action, pin_owner=pin_owner)
    if waiting is not None:
        _refuse(pin_reply, PIN_REFUSED_OTHER_VOICE, action, waiting)
        return None
    for key, existing in list(pending_actions.items()):
        if (
            thread_id
            and existing.get("thread_id") == thread_id
            and (
                existing.get("user") == action.get("user")
                or _reissued_for_owner(existing, action, pin_owner)
            )
        ):
            if refusal := _replacement_refused(existing, action):
                _refuse(
                    pin_reply,
                    refusal,
                    action,
                    key if refusal == PIN_REFUSED_IN_PROGRESS else None,
                )
                return None
            # Still the existing prompt's request: its owner's, and its voice's
            # even when another voice's turn followed it here (#1001).
            action = {
                **action,
                "user": existing.get("user"),
                "voice_thread": existing.get("voice_thread"),
            }
            if _same_request(existing, action) and existing.get("turn_id"):
                kept_id = key
                reissued_in_reply = bool(
                    existing.get("reply_turn")
                    and existing.get("reply_turn") == action.get("turn_id")
                )
                if reissued_in_reply and not prompt_renewable(existing):
                    # The prompt has taken all its replies, so the request
                    # said again starts a fresh one (answered by the next
                    # message) rather than one that promises a reply it
                    # cannot take. The attempts still carry over.
                    carried = {}
                else:
                    carried = {
                        name: existing[name]
                        for name in (
                            "turn_id",
                            "reply_turn",
                            "replies",
                            "renew",
                            "disclosed",
                        )
                        if name in existing
                    }
                    if reissued_in_reply:
                        carried["renew"] = True
            elif existing.get("turn_id") == action.get("turn_id"):
                _refuse(pin_reply, PIN_REFUSED_ONE_AT_A_TIME)
                return None
            replaced.append(key)

    carried.update(_carried_counts(pending_actions, replaced))
    for key in replaced:
        pending_actions.pop(key, None)
    while len(pending_actions) >= MAX_PENDING_ACTIONS:
        pending_actions.pop(next(iter(pending_actions)), None)

    # Stored again at the end either way: the newest prompt is the one a PIN
    # said next is followed to (`newest_pin_prompt`).
    action_id = kept_id or ulid.ulid_now()
    pending_actions[action_id] = {
        **action,
        "attempts": 0,
        **carried,
        "created_at": now.isoformat(),
    }
    _refuse(pin_reply, "")
    return action_id


def start_pin_turn(
    pending_actions: dict[str, dict[str, Any]],
    thread_id: str,
    text: str,
    turn_id: str | None = None,
) -> PinReply:
    """
    Open a user turn in a conversation and return its message as a PinReply.

    A pending action is answered by the user's next message or not at all:
    the first turn after the one that created it is its reply turn, and the
    prompt is dropped as that turn ends (`end_pin_turn`). A prompt the user
    moved on from ("never mind", or just another request) cannot be
    confirmed later by a number that happens to equal the PIN.

    While the user is still answering, the reply turn may keep the prompt
    for one more message: after a wrong or unreadable PIN, the request
    repeated, or a turn that failed (see `keep_pin_prompts`), up to
    MAX_PIN_REPLIES replies. `end_pin_turn` hands it to the next message;
    this function only gives it that message. Expired actions are dropped
    here.

    A prompt still waiting on another turn is left alone: one whose fixed
    line that turn has not delivered yet, or one whose PIN reply another
    voice's turn is handling. Each turn's end drops what it leaves
    unanswerable (`end_pin_turn`), so this turn starting must not cut off
    one still in progress (#1001).
    """
    reply = PinReply(text) if turn_id is None else PinReply(text, turn_id=turn_id)
    turn_id = reply.turn_id
    now = dt_util.utcnow()
    for key, action in list(pending_actions.items()):
        if pending_action_expired(action, now):
            pending_actions.pop(key, None)
            continue
        if action.get("thread_id") != thread_id or action.get("turn_id") == turn_id:
            continue
        if not action.get("disclosed"):
            continue
        if action.get("reply_turn") is None:
            action["reply_turn"] = turn_id
            action["replies"] = int(action.get("replies", 0) or 0) + 1
    return reply


def end_pin_turn(pending_actions: dict[str, dict[str, Any]], turn_id: str) -> None:
    """
    Drop the prompts this turn leaves that can no longer be answered.

    A prompt the turn made but never delivered (it failed or was cancelled
    before its reply), and a prompt the turn answered without keeping it for
    another message (`keep_pin_prompt`). Dropping them as the turn ends means
    a prompt still stored is live, so it can refuse another voice's request
    (`waiting_voice_prompt`) without a dead one blocking the conversation,
    and the next turn on the thread need not drop anything itself
    (`start_pin_turn`).

    A prompt the turn kept for another message is handed over here, not
    before: only once the turn has ended can the next message answer it, so
    another turn cannot take a PIN reply still in progress (#1001).
    """
    for key, action in list(pending_actions.items()):
        if action.get("turn_id") == turn_id and not action.get("disclosed"):
            pending_actions.pop(key, None)
        elif action.get("reply_turn") == turn_id:
            if action.pop("renew", False) and prompt_renewable(action):
                action["reply_turn"] = None
            else:
                pending_actions.pop(key, None)


def _only_a_pin_reply(text: str) -> bool:
    """
    Return True when every word of the text is a digit, a joiner or a PIN label.

    Punctuation and spacing do not count, so "PIN-code: 1, 2, 3, 4." qualifies;
    whether the digits make one number is pin_digits' call. A currency, math or
    other symbol that gives a number another meaning ("It's $1234", "50%") does,
    and so does "number" or "code" unless it follows "PIN".
    """
    previous = ""
    for token in _TOKEN_RE.findall(_ascii_digits(text)):
        if not re.match(r"\w", token):
            # A run of whitespace is one token, and category() takes one
            # character.
            if token.isspace():
                continue
            if token in _NOT_PIN_SYMBOLS or unicodedata.category(token) in {
                "Sc",
                "Sm",
            }:
                return False
            continue
        lowered = token.casefold()
        if not (
            _is_number(token)
            or lowered in _SPOKEN_DIGITS
            or lowered in _DIGIT_JOINERS
            or lowered == _SPOKEN_ZERO
            or lowered in _PIN_LABEL_WORDS
            or (lowered in _AFTER_PIN_WORDS and previous in _PIN_NUMBER_AFTER)
        ):
            return False
        previous = lowered
    return True


def waiting_pin_prompt(
    pending_actions: Mapping[str, dict[str, Any]], conversation_id: str, text: str
) -> dict[str, Any] | None:
    """
    Return the voice's PIN prompt this message may be answering, if any.

    On a device that recognizes voices each voice has its own thread, and a short
    spoken PIN is the utterance most likely to be attributed to the wrong one. A
    message holding one number of PIN length is looked up across the conversation's
    voices so it reaches the prompt instead of going to the model as an ordinary
    message; the PIN still decides. The message must say nothing but that number,
    PIN labels and fillers ("my PIN is 1234", "yes, 1234"), so a request that
    happens to hold one ("compare options one and two, three and four") stays
    with its speaker; the conversation agent follows such a message only when its
    number is the PIN (`pin_length_number`, `newest_pin_prompt`). Only a prompt a
    voice created is followed, so a typed request keeps its owner check.
    """
    if pin_length_number(text) is None or not _only_a_pin_reply(text):
        return None
    return newest_pin_prompt(pending_actions, conversation_id)


def pin_length_number(text: str) -> str | None:
    """Return the digits of the one number in the text when it is PIN length."""
    digits = pin_digits(text)
    if (
        digits is None
        or not CRITICAL_PIN_MIN_LEN <= len(digits) <= CRITICAL_PIN_MAX_LEN
    ):
        return None
    return digits


def newest_pin_prompt(
    pending_actions: Mapping[str, dict[str, Any]], conversation_id: str
) -> dict[str, Any] | None:
    """
    Return the newest prompt a voice of the conversation is waiting on.

    A voice's prompt is one whose turn the handler named the conversation for
    (``voice_conversation``), the same test the one-prompt rule uses, so a
    typed or automation conversation whose id has a colon is never taken for
    a voice. A prompt locked out after MAX_PIN_ATTEMPTS wrong PINs is not
    followed: no PIN can confirm it, and it no longer blocks another voice's
    request, so the PIN would go to that one instead (#1001).
    """
    now = dt_util.utcnow()
    for action in reversed(list(pending_actions.values())):
        if (
            action.get("voice_conversation") == conversation_id
            and action.get("disclosed")
            and action.get("reply_turn") is None
            and int(action.get("attempts", 0) or 0) < MAX_PIN_ATTEMPTS
            and not pending_action_expired(action, now)
        ):
            return action
    return None


def keep_pin_prompt(action: dict[str, Any], reply: PinReply | None) -> bool:
    """
    Keep the action's prompt for the user's next message, if this turn answers it.

    Returns False when it is not kept: this is not the prompt's reply turn, or
    the prompt can take no more replies (its MAX_PIN_REPLIES replies taken, or
    its request locked out after MAX_PIN_ATTEMPTS wrong PINs; see
    `prompt_renewable`).
    """
    if reply is None or action.get("reply_turn") != reply.turn_id:
        return False
    if not prompt_renewable(action):
        return False
    action["renew"] = True
    return True


def prompt_renewable(action: Mapping[str, Any]) -> bool:
    """
    Return True while the prompt can take another reply.

    Not once it has taken all its MAX_PIN_REPLIES replies, nor once its
    request is locked out after MAX_PIN_ATTEMPTS wrong PINs: no PIN can
    confirm it, so the reply must not offer it again (#1001).
    """
    return (
        int(action.get("replies", 0) or 0) < MAX_PIN_REPLIES
        and int(action.get("attempts", 0) or 0) < MAX_PIN_ATTEMPTS
    )


def keep_pin_prompts(
    pending_actions: dict[str, dict[str, Any]], reply: PinReply
) -> None:
    """
    Keep every prompt this turn answers for the user's next message.

    For a turn that failed (a model or graph error): the user's reply never
    got an answer, so they can send the PIN again.
    """
    for action in pending_actions.values():
        keep_pin_prompt(action, reply)


def prompts_awaiting_reply(
    pending_actions: Mapping[str, dict[str, Any]], reply: PinReply
) -> list[dict[str, Any]]:
    """
    Return the actions whose PIN prompt the user's next message may answer.

    A prompt made this turn, and one this turn answered that was kept for
    another message (`keep_pin_prompt`), while it can still take one.
    """
    return [
        action
        for action in pending_actions.values()
        if action.get("turn_id") == reply.turn_id
        or (
            action.get("reply_turn") == reply.turn_id
            and action.get("renew")
            and prompt_renewable(action)
        )
    ]


def refusal_line_due(
    pending_actions: Mapping[str, Mapping[str, Any]], reply: PinReply
) -> bool:
    """
    Return True when the turn's reply carries a line for a refused request.

    When another prompt refused it (`PinReply.refused_for_a_prompt`), unless
    this turn's PIN ran an action or the refusing prompt is the one this turn
    is answering: then there is nothing for the speaker to wait for.
    conversation.py builds the line (`_refusal_line`) after the same test.
    """
    if not reply.refused_for_a_prompt or reply.confirmed:
        return False
    refusing = pending_actions.get(reply.waiting_action_id or "")
    return refusing is None or refusing.get("reply_turn") != reply.turn_id


def pin_lines_follow(
    pending_actions: Mapping[str, dict[str, Any]], reply: PinReply
) -> bool:
    """
    Return True when the turn's reply carries a fixed PIN line.

    The lines themselves are built in conversation.py (`_pin_lines`) from the
    same facts: a PIN from this message ran an action (its outcome), a PIN
    from it failed the check, its request was refused for another voice's
    prompt, or a prompt awaits the user's next message.
    The graph's round-limit guard uses this to add nothing when a line will
    be the reply.
    """
    return bool(
        reply.confirmed
        or reply.spent
        or refusal_line_due(pending_actions, reply)
        or prompts_awaiting_reply(pending_actions, reply)
    )


def disclose_pin_prompts(
    pending_actions: Mapping[str, dict[str, Any]], reply: PinReply
) -> list[dict[str, Any]]:
    """
    Mark the prompts this turn's reply names as delivered, and return them.

    Called once the fixed line naming each action is in the reply. Only a
    disclosed prompt can be answered (`start_pin_turn`): the user has been
    told, in words the model did not choose, what their PIN would run.
    """
    actions = prompts_awaiting_reply(pending_actions, reply)
    for action in actions:
        action["disclosed"] = True
    return actions


def thread_has_pending_action(
    pending_actions: Mapping[str, Mapping[str, Any]], thread_id: str | None
) -> bool:
    """Return True when this conversation has an unexpired pending action."""
    if not thread_id:
        return False
    now = dt_util.utcnow()
    return any(
        action.get("thread_id") == thread_id and not pending_action_expired(action, now)
        for action in pending_actions.values()
    )


# Marks a rule copy `rule_entities.expand_critical_rules` makes for one entity:
# it matches that entity id exactly, not as a substring. Internal: removed from
# stored rules, so a user rule can never be narrowed by carrying it. The copy
# keeps the user rule's `entity_match`, so a reader that does not know this
# key still reads it as the rule it was copied from.
CRITICAL_RULE_EXACT_ENTITY = "_exact_entity"
# Also on a copy: its entity's registry id, which a device action or a target
# may name it by (#804). Internal like the marker above.
CRITICAL_RULE_REGISTRY_ID = "_registry_id"
INTERNAL_RULE_KEYS = frozenset({CRITICAL_RULE_EXACT_ENTITY, CRITICAL_RULE_REGISTRY_ID})
# A rule holding only alarm panels that can be disarmed without a code typed
# in (#1055): `rule_entities.expand_critical_rules` replaces it with one copy
# per such panel. Matched as a plain rule, it holds every panel.
CRITICAL_RULE_PANEL_WITHOUT_CODE = "panel_without_code"


@dataclass(frozen=True)
class TargetParts:
    """
    What a call's targets name, for matching per-entity rule copies (#804).

    ``indirect``: an area, device, floor or label. ``opaque``: anything that
    could name any entity (``all``, a template, a group, or no target at
    all).
    """

    entities: tuple[str, ...] = ()
    registry_ids: frozenset[str] = frozenset()
    indirect: bool = False
    opaque: bool = False

    def merge(self, other: TargetParts) -> TargetParts:
        """Return the targets of both."""
        return TargetParts(
            entities=self.entities + other.entities,
            registry_ids=self.registry_ids | other.registry_ids,
            indirect=self.indirect or other.indirect,
            opaque=self.opaque or other.opaque,
        )

    @property
    def unresolved(self) -> bool:
        """Return True unless every target is a named entity id."""
        return (
            self.indirect or self.opaque or bool(self.registry_ids) or not self.entities
        )


def exact_copy_reached(rule: Mapping[str, str], targets: TargetParts) -> bool:
    """
    Return True if a per-entity copy's entity may be among these targets.

    An area, device, floor or label always may: Home Assistant skips a hidden
    entity there, but what else in it drives the entity (a group, a template
    switch, an automation it triggers) cannot all be known (#804).
    """
    return (
        targets.opaque
        or targets.indirect
        or rule_entity_matches(rule, targets.entities)
        or (rule.get(CRITICAL_RULE_REGISTRY_ID) or "").lower() in targets.registry_ids
    )


def rule_entity_matches(rule: Mapping[str, str], entity_ids: Sequence[str]) -> bool:
    """
    Return True when a rule's entity filter admits one of these entity ids.

    The ids are lowercased. A rule with no filter admits any. A comma-joined
    id ("cover.a, cover.b") is read as the ids it lists for an exact match.
    """
    if exact := (rule.get(CRITICAL_RULE_EXACT_ENTITY) or "").lower():
        return any(
            exact == part.strip() for entity in entity_ids for part in entity.split(",")
        )
    entity_match = (rule.get("entity_match") or "").lower()
    return not entity_match or any(entity_match in e for e in entity_ids)


def matches_critical_rule(  # noqa: PLR0913
    *,
    domain: str,
    service: str,
    entity_ids: Sequence[str],
    critical_actions: Iterable[Mapping[str, str]],
    unresolved_target: bool = False,
    targets: TargetParts | None = None,
) -> bool:
    """
    Return True when a domain/service call matches a critical-action rule.

    Shared by the conversation-tool guard (``_is_critical_action``) and the
    automation-content guard (``automation_pin``) so both enforce identical
    rule semantics.

    ``unresolved_target`` fails closed for ``entity_match`` rules: when a call
    targets an area, device, label, or template, the entity IDs it will hit are
    unknown at check time, so an otherwise-matching rule is treated as a match.
    ``targets``, when given, says what the unresolved part is, so a
    per-entity copy matches only if its entity may be among them.
    """
    domain = domain.lower()
    service = service.lower()
    entities = [e.lower() for e in entity_ids]

    for rule in critical_actions:
        rule_domain = (rule.get("domain") or "").lower()
        rule_service = (rule.get("service") or "").lower()

        if rule_domain and rule_domain != domain:
            continue
        if rule_service and rule_service != service:
            continue
        if targets is not None and rule.get(CRITICAL_RULE_EXACT_ENTITY):
            # A per-entity copy is held only when its entity may be among the
            # targets: by id, by registry id, or anything not named (#804).
            if exact_copy_reached(rule, targets):
                return True
            continue
        if not unresolved_target and not rule_entity_matches(rule, entities):
            continue
        return True
    return False


def _payload_target(tool_args: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """
    Return the (name, entity_id) a payload may carry, as HA will read them.

    HA reads a name of "all" as no name, so a single entity id the model gave
    is the better target; a list of ids is read like one id.
    """
    name = tool_args.get("name")
    if name == INTENT_NAME_ALL or not isinstance(name, str) or not name:
        name = None
    entity_id = tool_args.get("entity_id") or tool_args.get("entity_ids")
    if isinstance(entity_id, list):
        entity_id = entity_id[0] if entity_id else None
    if not isinstance(entity_id, str) or not entity_id:
        entity_id = None
    return name, entity_id


def _lock_payload(
    tool_args: Mapping[str, Any], name: str | None, entity_id: str | None
) -> dict[str, Any]:
    """Return the payload for a lock intent, narrowed to one lock or one place."""
    if not entity_id and name:
        slug = str(name).strip().lower().replace(" ", "_")
        entity_id = f"lock.{slug}"
    payload: dict[str, Any] = {
        "domain": ["lock"],
        "service": tool_args.get("service"),
    }
    # The payload must carry a target NAME. HA's turn-on/turn-off intents
    # resolve targets from name/area/floor and never read an `entity_id`
    # slot (`helpers/intent.py` contains no such lookup), while `domains`
    # alone already satisfies `MatchTargetsConstraints.has_constraints` --
    # so domain+entity_id sails past the "cannot target all devices" guard
    # and matches EVERY exposed lock. `_filter_by_name` accepts an entity
    # id as the name value, so one key narrows both shapes to one entity.
    if target := (name or entity_id):
        payload["name"] = target
    if entity_id:
        payload["entity_id"] = entity_id
    # The area or floor the user named narrows a call with no name to
    # the locks there, rather than every lock in the home.
    # HA reads a number as text (floor 0 is the floor "0"), so only a
    # missing or blank value is dropped; dropping 0 would widen the call
    # to every lock in the home.
    for key in ("area", "floor"):
        value = tool_args.get(key)
        if value is not None and not (isinstance(value, str) and not value.strip()):
            payload[key] = value
    if code := tool_args.get("code"):
        payload["code"] = code
    return payload


def _alarm_payload(tool_args: Mapping[str, Any]) -> dict[str, Any]:
    """Return the payload for an alarm panel intent."""
    payload: dict[str, Any] = {
        "domain": ["alarm_control_panel"],
        "service": tool_args.get("service"),
    }
    for key in ("entity_id", "code", "state"):
        if value := tool_args.get(key):
            payload[key] = value
    return payload


# How a tool's arguments are prepared before it runs (#836): see
# `indirect_pin.tool_args_kind`.
BUILTIN_INTENT = "builtin_intent"
OTHER_INTENT = "other_intent"
NOT_AN_INTENT = "not_an_intent"
# A tool named like one of Home Assistant's own intent or script tools that
# another API runs, such as a remote Home Assistant over MCP (#840): its
# arguments go as given, and this Home Assistant's devices say nothing of it.
REMOTE_TOOL = "remote_tool"


def is_intent_tool(tool_name: str) -> bool:
    """Return True for one of Home Assistant's built-in intent tools."""
    return base_tool_name(tool_name).startswith("Hass")


def narrow_intent_args(tool_args: dict[str, Any]) -> dict[str, Any]:
    """
    Send an entity id as the name for an intent that is not a built-in one.

    An intent script matches its targets from the name, area, floor and
    domain slots as the built-in intents do, and ignores an entity id: with a
    domain and no name, every device of the domain matched. Its other slots
    are its own and are kept (#836 review).
    """
    name, entity_id = _payload_target(tool_args)
    if declared_domains(tool_args) and not name and entity_id:
        return {**tool_args, "name": entity_id}
    return tool_args


def minimal_payload_for_domain(
    tool_args: dict[str, Any], tool_name: str
) -> dict[str, Any]:
    """
    Return the payload an intent tool is sent with, reduced to its slots.

    The normal tool path applies this after the critical-action guard, and
    the PIN confirmation applies it to the held call before running it, so
    the two send the same payload (the fixed line names what this sends).
    Only Home Assistant's own intents are reduced: a script, intent script
    or service tool reads its own arguments, and one with a `domain: lock`
    argument lost the rest of them (#836).
    """
    if not is_intent_tool(tool_name):
        return tool_args
    domains = tool_args.get("domain") or []
    domains = domains if isinstance(domains, list) else [domains]
    domain = str(domains[0]).lower() if domains else ""
    name, entity_id = _payload_target(tool_args)

    if domain == "lock":
        return _lock_payload(tool_args, name, entity_id)
    if domain == "alarm_control_panel":
        return _alarm_payload(tool_args)
    # Any other domain: HA's intents ignore an entity id, so without a name
    # the whole domain acts. An entity id the model gave is sent as the name
    # (`_filter_by_name` accepts one), which narrows the call to that device.
    if domain and not name and entity_id:
        return {**tool_args, "name": entity_id}
    return tool_args


# The target name Home Assistant's intents read as "no name".
INTENT_NAME_ALL = "all"


# How long one failed target's name may be, as the fixed line shows it: a
# longer one is cut, the cut shown (#948 review).
FAILED_TARGET_MAX_LEN = 80

# Quote marks a device's own name may carry, read in a fixed line as its end:
# shown as apostrophes. The lines' own marks (" „ “ ”), the fullwidth one,
# and the marks that look like them in common fonts (#948 review).
QUOTE_MARKS = str.maketrans(
    dict.fromkeys(
        '"\u201c\u201d\u201e\u201f\uff02\u2033\u2036\u02ba\u02dd\u3003'
        "\u05f4\u275d\u275e\u301d\u301e\u301f\U0001f676\U0001f677\U0001f678",
        "'",
    )
)

# Before 2026.11, HA paired each call's result with the target in the order
# the calls finished (`zip(states, asyncio.as_completed(...))`), so a failed
# list could name the device that acted. Its count was right (#948 review).
# int() so pyright compares versions, not HA's Final literals (2026.12).
_HA_VERSION = (int(MAJOR_VERSION), int(MINOR_VERSION))
INTENT_RESULTS_NAME_THEIR_TARGETS = _HA_VERSION >= (2026, 11)


class IntentResults(NamedTuple):
    """What an action intent reports it did (#948)."""

    acted: int
    failed: int
    # The failed devices by name, when HA's names can be trusted; may be
    # fewer than `failed`.
    names: tuple[str, ...]
    # False when HA's success and failed lists may name the wrong devices,
    # so neither the names nor the lists reach the model.
    names_known: bool = True


def loads_or_none(text: str) -> Any | None:
    """
    Return the JSON in a tool's text, or None if it cannot be decoded.

    Not only malformed JSON: a number past Python's digit limit raises a
    plain ValueError and deep nesting a RecursionError, and a tool's
    unreadable text must not fail a call that ran (#1007 review).
    """
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def _mcp_text_json(response: Any) -> Any | None:
    """
    Return the JSON a remote MCP tool sent as its only text item, or None.

    Home Assistant's MCP server sends an intent response as JSON text, and its
    MCP client hands it on nested, as ``{"content": [{"type": "text", "text":
    "{...}"}], "isError": false}`` (#1007). Its other keys differ by release
    (``_meta`` from 2026.11, ``meta`` before), so they are not checked: the
    text must still read as an action intent to count.
    """
    if not isinstance(response, dict):
        return None
    content = response.get("content")
    if not isinstance(content, list) or len(content) != 1:
        return None
    item = content[0]
    if not isinstance(item, dict) or item.get("type") != "text":
        return None
    text = item.get("text")
    # Only an intent response is read here, so other text is not decoded a
    # second time: `_mcp_reports_failure` reads every item (#1067).
    if not isinstance(text, str) or '"action_done"' not in text:
        return None
    decoded = loads_or_none(text)
    try:
        # What is read here is sent on re-encoded; what cannot be is not read.
        json.dumps(decoded, default=str)
    except (ValueError, RecursionError):
        return None
    return decoded


def _reports_failure(result: dict[str, Any]) -> bool:
    """
    Return True when a tool's own JSON object says the call failed.

    ``success`` decides when it is a boolean, so a call that says it worked
    is never read as failed for a note it carries beside that (#1067 review).
    Without it, a non-empty ``error`` or a ``status`` of "error" counts. A
    ``warning`` does not: on another server's tool it need not mean the call
    did not act, and a call wrongly read as failed invites a repeat.
    """
    success = result.get("success")
    if isinstance(success, bool):
        return not success
    return bool(result.get("error")) or result.get("status") == "error"


def _mcp_reports_failure(response: dict[str, Any]) -> bool:
    """
    Return True when an MCP tool's text says the call failed (#1067).

    A tool reached over MCP (a remote Home Assistant's GetLiveContext or
    script, any MCP server's tool) can answer ``{"success": false, "error":
    "..."}`` as text with the MCP error flag unset. Every text item is read,
    whatever its length: a failure can come with a second item, or with a
    long error. Only a JSON object counts: plain text that mentions an error
    does not.

    Home Assistant hands on no mark of where a result came from, so an MCP
    result is told by its shape: a ``content`` list and no ``success`` of its
    own, which an MCP result never has. A result with one is the tool's own
    answer, and text it carries is its data (#1067 review). Nor is an intent
    response read here, as the result itself or as any of its items: an
    action intent's devices are read by `intent_results`, and one that acted
    on some of them must stay a partial run, never a failure to try again.
    """
    content = response.get("content")
    if not isinstance(content, list) or "success" in response:
        return False
    if "response_type" in response:
        return False
    reports = []
    for item in content:
        if not isinstance(item, dict) or item.get("type") != "text":
            continue
        text = item.get("text")
        inner = loads_or_none(text) if isinstance(text, str) else None
        if isinstance(inner, dict):
            if "response_type" in inner:
                return False
            reports.append(inner)
    return any(_reports_failure(report) for report in reports)


def _action_intent_response(response: Any) -> tuple[dict[str, Any], bool] | None:
    """
    Return an action intent's response and whether it came over MCP, or None.

    Only that shape counts (``response_type`` "action_done" with ``success``
    and ``failed`` lists), here or inside a remote MCP tool's text, so a
    tool's arbitrary result is never taken for one.
    """
    if isinstance(response, str):
        response = loads_or_none(response)
    remote = False
    inner = _mcp_text_json(response)
    if inner is not None:
        response, remote = inner, True
    if not isinstance(response, dict) or response.get("response_type") != (
        "action_done"
    ):
        return None
    data = response.get("data")
    if not isinstance(data, dict):
        return None
    if not isinstance(data.get("success"), list) or not isinstance(
        data.get("failed"), list
    ):
        return None
    return response, remote


def intent_results(response: Any) -> IntentResults | None:
    """
    Return what an action intent's response reports it did, or None.

    Home Assistant's action intents succeed when at least one target acted
    and list the rest in ``data.failed``, so a call can have half worked
    (#948). Only that shape counts (``response_type`` "action_done" with
    ``success`` and ``failed`` lists): a script's or service's own result
    carrying a ``failed`` field is not read as one. Only entity successes
    count as acting: HA lists a matched area or floor as a success before
    any device is called, so a call whose every device failed still reads as
    succeeded (#948 review). Names are one line, bounded; a blank name, or
    one another device of the call shares (failed or not), gives way to the
    entity id, so the failed device can be told apart. No names on a Home
    Assistant that may have paired them wrongly, which includes a remote one
    reached over MCP: its version is not known here (#1007).
    """
    found = _action_intent_response(response)
    if found is None:
        return None
    payload, remote = found
    success, failed = payload["data"]["success"], payload["data"]["failed"]
    acted = [t for t in success if isinstance(t, dict) and t.get("type") == "entity"]
    if remote or not INTENT_RESULTS_NAME_THEIR_TARGETS:
        return IntentResults(len(acted), len(failed), (), names_known=False)

    def _label(value: Any) -> str:
        # As the fixed line shows it, so two names that read alike there are
        # told apart here (#948 review).
        text = " ".join(str(value or "").split()).translate(QUOTE_MARKS)
        if len(text) > FAILED_TARGET_MAX_LEN:
            text = text[: FAILED_TARGET_MAX_LEN - 1] + "\u2026"
        return sanitize_tool_text(text, limit=FAILED_TARGET_MAX_LEN)

    entries = [
        (_label(t.get("name")), _label(t.get("id")))
        for t in failed
        if isinstance(t, dict)
    ]
    # Across the call's devices, so a failed "Door" is not named like the
    # "Door" that acted.
    counts = Counter(name for name, _ in entries)
    counts.update(_label(t.get("name")) for t in acted)
    names = [
        entity_id if entity_id and (not name or counts[name] > 1) else name
        for name, entity_id in entries
    ]
    return IntentResults(len(acted), len(failed), tuple(n for n in names if n))


def with_failure_note(response: Any, results: IntentResults) -> dict[str, Any]:
    """
    Return an action intent's result with a fixed note on what failed (#948).

    The note is fixed wording and the names stay data, in a list. On a Home
    Assistant that may have paired each result with the wrong device, the
    names are taken out of the result itself (its success and failed lists,
    and the `action_performed` line built from them), and the note says
    which devices failed is not known, so the model cannot name the wrong
    one (#948 review). A remote Home Assistant's result is read out of the
    MCP text it came in (#1007).
    """
    found = _action_intent_response(response)
    if found is not None:
        out = dict(found[0])
    else:  # Not reached: callers pass what intent_results read.
        out = dict(response) if isinstance(response, dict) else {}
    if not results.names_known:
        out.pop("action_performed", None)
        data = out.get("data")
        if isinstance(data, dict):
            out["data"] = {
                **data,
                "success": "withheld: may name the wrong devices",
                "failed": "withheld: may name the wrong devices",
            }
    if not results.acted:
        out["failure"] = "No device acted; tell the user the action failed."
    elif results.names:
        out["partial_failure"] = (
            "Only part of the action ran; tell the user which devices failed."
        )
    else:
        out["partial_failure"] = (
            "Only part of the action ran; this Home Assistant cannot say which "
            "devices failed. Tell the user how many, and to check them."
        )
    out["failed_count"] = results.failed
    if results.names:
        out["failed_devices"] = list(results.names)
    return out


def parse_tool_response(
    response: Any, tool_args: dict[str, Any]
) -> tuple[str, str | None]:
    """
    Return (content, status) from a tool response.

    Shared by the normal tool path and the PIN confirmation, so a tool that
    reports failure in its payload (`success: false`, a non-empty `error` or
    `status: "error"` with no `success`, a `warning`, an alarm that did not
    change state) reads as a failure on both. So does a tool
    reached over MCP that reports it inside its text (#1067). An action intent
    that acted on some devices only (``data.failed``) reads as
    TOOL_STATUS_PARTIAL, and one where no device acted as a failure, each with
    a note listing what failed (#948).
    """
    parsed: dict[str, Any] | None = None
    if isinstance(response, dict):
        parsed = response
    elif isinstance(response, str):
        decoded = loads_or_none(response)
        # A JSON list, number or bool carries no status fields.
        parsed = decoded if isinstance(decoded, dict) else None

    status: str | None = None
    content_str = json.dumps(response, default=str)
    if parsed is None:
        return content_str, status
    # Before 2026.10 Home Assistant hands on a remote MCP result as a dict with
    # its error flag in it, not as ToolResult.error (#1007 review).
    if parsed.get("isError") is True and isinstance(parsed.get("content"), list):
        return content_str, "error"
    # A tool reached over MCP that reports its own failure in its text, with
    # the error flag unset (#1067). The text stays as it came: the model
    # reads the tool's own words, and only the status is ours.
    if _mcp_reports_failure(parsed):
        return content_str, "error"

    warning = parsed.get("warning")
    result_text = (
        parsed.get("result_text") or parsed.get("response") or parsed.get("result")
    )
    inferred_state = parsed.get("inferred_state")

    domains = tool_args.get("domain") or []
    domains = domains if isinstance(domains, list) else [domains]
    is_alarm = any(str(d).lower() == "alarm_control_panel" for d in domains)
    service = str(tool_args.get("service") or "").lower()

    if warning:
        status = "error"
        content_str = str(result_text or warning)
    elif _reports_failure(parsed):
        # The rule the MCP text follows (#1067), so a local tool answering
        # only {"error": "..."} is a failure too, not "PIN accepted" (#1078).
        # Home Assistant's own tools that set error set its error flag too.
        status = "error"
        if parsed.get("success") is False:
            content_str = str(result_text or "Action failed.")
        # Otherwise the tool's own JSON stays as it came, as for MCP text: a
        # "result" or "message" beside the error must not hide the failure.
    elif is_alarm:
        if "arm" in service and inferred_state not in {
            "armed",
            "armed_home",
            "armed_away",
            "armed_night",
            "arming",
        }:
            status = "error"
            content_str = str(
                result_text
                or f"Alarm did not change state (panel_state={inferred_state})."
            )
        if "disarm" in service and inferred_state not in {
            "disarmed",
            "disarming",
        }:
            status = "error"
            content_str = str(
                result_text
                or f"Alarm did not change state (panel_state={inferred_state})."
            )

    results = intent_results(parsed) if status is None else None
    if results is not None and results.failed:
        status = TOOL_STATUS_PARTIAL if results.acted else "error"
        content_str = json.dumps(with_failure_note(parsed, results), default=str)

    return content_str, status


def script_reported_failure(data: Any) -> str | None:
    """
    Return what a script said when it reported its own failure, else None.

    Home Assistant's script tool answers ``{"result": <the script's response
    variable>}`` with its error flag unset, so a script that answers
    ``{"success": false, "error": "Lock jammed"}`` read as done (#1097). Only
    that exact shape, and only ``success: false``: the response is the
    script's own data, and a bare ``error`` may be a soft note about a later
    step after it acted. The script may have acted before it failed, so the
    callers say it may have run, never that it failed (no retry).
    """
    if isinstance(data, str):
        data = loads_or_none(data)
        if isinstance(data, str):
            # Encoded once more on the way, as `_result_succeeded` reads it.
            data = loads_or_none(data)
    if not isinstance(data, dict) or set(data) != {"result"}:
        return None
    result = data["result"]
    if not isinstance(result, dict) or result.get("success") is not False:
        return None
    for key in ("error", "message", "reason"):
        text = result.get(key)
        if isinstance(text, str) and text.strip():
            return text
    return "success: false"


def drop_empty_args(tool_args: dict[str, Any]) -> dict[str, Any]:
    """Remove empty/None argument values, which HA's tool schemas reject."""
    cleaned: dict[str, Any] = {}
    for key, val in tool_args.items():
        if val is None:
            continue
        if isinstance(val, str) and not val.strip():
            continue
        if isinstance(val, list) and all((not v and v != 0) for v in val):
            continue
        cleaned[key] = val
    return cleaned


def sanitize_tool_args(tool_args: dict[str, Any]) -> dict[str, Any]:
    """Remove empty/None slot values for HA intent tools to avoid validation errors."""
    cleaned = drop_empty_args(tool_args)
    if "domain" in cleaned and isinstance(cleaned["domain"], str):
        cleaned["domain"] = [cleaned["domain"]]
    return cleaned


LOCK_DOMAIN = "lock"
ALARM_DOMAIN = "alarm_control_panel"
# The word a lock name may carry or leave off ("Front Door" / "Front Door Lock").
_LOCK_WORD = "lock"
# The assistant this agent answers as; Assist exposure is kept per assistant.
# The same value as `automation_targets._ASSISTANT`, kept here because
# importing that module would make a cycle (it imports automation_pin).
_ASSIST_ASSISTANT = "conversation"


def declared_domains(tool_args: Mapping[str, Any]) -> set[str]:
    """Return the domains a call declares, read the way the normalizers read them."""
    domains = tool_args.get("domain") or []
    domains = domains if isinstance(domains, list) else [domains]
    return {str(d).strip().lower() for d in domains if str(d).strip()}


def entity_domain(entity_id: Any) -> str:
    """Return the domain of an entity id ("lock" for "lock.front_door")."""
    return str(entity_id).strip().lower().partition(".")[0]


def _match_names(  # noqa: PLR0913
    hass: HomeAssistant,
    name: str,
    domain: str | None = None,
    *,
    area: str | None = None,
    floor: str | None = None,
    exposed_only: bool = True,
) -> list[State] | None:
    """
    Return the entities HA's matcher finds for `name`.

    With `exposed_only`, limited to entities exposed to Assist, as HA's own
    intent handlers are, so a hidden device never becomes a call's target or
    shows in a PIN line (#716); with no exposure settings to read, nothing
    matches. None when the matcher raised, which is logged.
    """
    from homeassistant.components.homeassistant.const import (  # noqa: PLC0415
        DATA_EXPOSED_ENTITIES,
    )

    # HA's own comparison: exact, so " all " stays a name it looks up.
    if name == INTENT_NAME_ALL:
        return []
    if exposed_only and DATA_EXPOSED_ENTITIES not in hass.data:
        return []
    try:
        result = intent.async_match_targets(
            hass,
            intent.MatchTargetsConstraints(
                name=name,
                area_name=area,
                floor_name=floor,
                domains=[domain] if domain else None,
                assistant=_ASSIST_ASSISTANT if exposed_only else None,
                allow_duplicate_names=True,
            ),
        )
    except Exception:
        LOGGER.warning("Could not match the name %r", name, exc_info=True)
        return None
    return list(result.states) if result.is_match else []


def _name_matches_only(hass: HomeAssistant | None, name: Any, domain: str) -> bool:
    """Return True when HA's matcher resolves `name` to `domain` and nothing else."""
    if hass is None or not isinstance(name, str) or not name.strip():
        return False
    matches = _match_names(hass, name)
    return bool(matches) and all(state.domain == domain for state in matches)


def maybe_fill_lock_entity(  # noqa: PLR0911
    tool_args: dict[str, Any], hass: HomeAssistant | None
) -> dict[str, Any]:
    """
    Name the one lock a lock call means when HA cannot match it as given.

    Matched with Home Assistant's own matcher, so a name in any language or
    an alias reads as HA reads it, within the area and floor the call names.
    A name HA already matches to a lock, exposed or not, is left as is.
    Otherwise the name with a trailing "lock" added or removed ("Front Door"
    for "Front Door Lock", and the reverse) is tried among the locks exposed
    to Assist, and only when exactly one lock answers is it filled in, by its
    entity id: HA reads an entity id given as the name as that one entity,
    where a friendly name or an alias can match others too. Never a near
    match: comparing names reduced to ASCII sent a call meant for one lock,
    or another device, to a different door (#782), so a name that matches no
    lock is left for Home Assistant to refuse.
    """
    if not hass or tool_args.get("entity_id"):
        return tool_args
    if LOCK_DOMAIN not in declared_domains(tool_args):
        return tool_args
    name = tool_args.get("name")
    if not isinstance(name, str) or not name.strip() or name == INTENT_NAME_ALL:
        return tool_args
    try:
        area = _slot_text(tool_args.get("area"))
        floor = _slot_text(tool_args.get("floor"))
    except _UnclassifiableSlotError:
        return tool_args
    as_given = _match_names(
        hass, name, LOCK_DOMAIN, area=area, floor=floor, exposed_only=False
    )
    if as_given is None or as_given:
        return tool_args

    stripped = name.strip()
    variants = [f"{stripped} {_LOCK_WORD}"]
    if stripped.casefold().endswith(f" {_LOCK_WORD}"):
        variants.append(stripped[: -len(_LOCK_WORD)].strip())
    found: set[str] = set()
    for variant in variants:
        matches = _match_names(hass, variant, LOCK_DOMAIN, area=area, floor=floor)
        if matches is None:
            return tool_args
        found.update(state.entity_id for state in matches)
    if len(found) == 1:
        (entity_id,) = found
        tool_args["entity_id"] = entity_id
        tool_args["name"] = entity_id
    return tool_args


# Separator Home Assistant puts between a tool's namespace and its own name.
# HA 2026.9 moved the built-in intent tools into per-integration `llm.py`
# modules that name them `f"{DOMAIN}__{intent_type}"` (`intent__HassTurnOff`,
# `light__HassLightSet`, `homeassistant__GetLiveContext`), and `MergedAPI`
# wraps tools from multiple APIs in a `NamespacedTool` that prepends a second
# prefix. Every comparison against a known tool name must therefore run on the
# base name: a bare-name check silently stops matching after an HA upgrade,
# which is how the critical-action PIN gate and the actuation classifier both
# went dead without a single error in the log.
TOOL_NAMESPACE_SEP = "__"


def base_tool_name(name: str) -> str:
    """Return a tool name with any Home Assistant namespace prefixes stripped."""
    if not name:
        return name
    return name.rsplit(TOOL_NAMESPACE_SEP, 1)[-1]


# Longest tool name the model providers accept (OpenAI and Gemini cap at 64).
_TOOL_NAME_MAX_LEN = 64
_REMOTE_PREFIX_FALLBACK = "remote"
_REMOTE_NAME_HASH_LEN = 8
_REMOTE_PREFIX_MAX_LEN = 16


def remote_tool_prefix(api_name: str) -> str:
    """Return the prefix a remote Home Assistant's tool names start with."""
    prefix = re.sub(r"[^a-z0-9]+", "_", api_name.casefold()).strip("_")
    if not prefix:
        prefix = _REMOTE_PREFIX_FALLBACK
    if not prefix[0].isalpha():
        prefix = f"r_{prefix}"
    return prefix


def remote_tool_name(api_name: str, name: str, salt: str | None = None) -> str:
    """
    Return the name the agent sees for a remote Home Assistant's tool (#843).

    A remote Home Assistant offers its tools under this one's names
    (`intent__HassTurnOn`), and the agent can be given one tool per name, so
    the remote one is named after its server (`upstairs_ha__intent__HassTurnOn`):
    the same name every time. Letters, digits and `_` only, starting with a
    letter, at most 64 characters. A name that does not fit, had other
    characters, or is given a `salt` (the API's id, when two servers' names
    read alike or the name is taken) gets a short hash in its prefix and keeps
    its own end.
    """
    prefix = remote_tool_prefix(api_name)
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", name)
    full = f"{prefix}{TOOL_NAMESPACE_SEP}{safe}"
    if salt is None and len(full) <= _TOOL_NAME_MAX_LEN and safe == name:
        return full
    digest = hashlib.sha256(f"{api_name}\0{salt or ''}\0{name}".encode()).hexdigest()
    prefix = f"{prefix[:_REMOTE_PREFIX_MAX_LEN]}_{digest[:_REMOTE_NAME_HASH_LEN]}"
    room = _TOOL_NAME_MAX_LEN - len(prefix) - len(TOOL_NAMESPACE_SEP)
    return f"{prefix}{TOOL_NAMESPACE_SEP}{safe[-room:]}"


def _remote_server_text(api_name: str) -> str:
    """Return a remote server's name on one clean, bounded line."""
    return sanitize_tool_text(" ".join(api_name.split()), limit=60)


def remote_tool_label(api_name: str) -> str:
    """Return the label a remote Home Assistant's tool description starts with."""
    return f"[{_remote_server_text(api_name)}, another Home Assistant]"


# Words of a remote server's name that do not say which house it is: Home
# Assistant names every MCP entry "home-assistant" until renamed, and "the
# house lights" means this one (#848).
_GENERIC_HOUSE_WORDS = frozenset({"assistant", "home", "house", "server"})
_HOUSE_WORD_RE = re.compile(r"[^\W_]+")


def remote_house_words(api_name: str) -> str:
    """
    Return the words of a remote server's name that say which house it is.

    Tool search ranks a remote Home Assistant's tools on them, in the index
    and the keyword fallback alike, so a request naming that house ranks its
    tools above this one's namesakes (#848). Empty for a generic name.
    """
    return " ".join(
        word
        for word in _HOUSE_WORD_RE.findall(_remote_server_text(api_name))
        if word.casefold() not in _GENERIC_HOUSE_WORDS
    )


def is_on_off_intent(tool_name: str) -> bool:
    """Return True for the HA turn-on/turn-off intent tools, namespaced or not."""
    return base_tool_name(tool_name) in {"HassTurnOn", "HassTurnOff"}


def normalize_intent_for_alarm(
    tool_name: str, tool_args: dict[str, Any], hass: HomeAssistant | None
) -> dict[str, Any]:
    """
    Route alarm control panel intents to the proper service.

    A call is for an alarm panel when the model declares that domain, or
    declares none and Home Assistant's matcher resolves the name to alarm
    panels only. Never from the letters of the name: "Security Light" was
    sent to the alarm tool, and "Security Door Lock" lost its lock (#782).
    """
    if not is_on_off_intent(tool_name):
        return tool_args

    declared = declared_domains(tool_args)
    if declared:
        is_alarm = ALARM_DOMAIN in declared
    else:
        is_alarm = _name_matches_only(hass, tool_args.get("name"), ALARM_DOMAIN)
    if not is_alarm:
        return tool_args

    is_arm = base_tool_name(tool_name) == "HassTurnOn"
    desired_service = "alarm_arm_home" if is_arm else "alarm_disarm"
    return {
        **tool_args,
        "domain": [ALARM_DOMAIN],
        "service": desired_service,
    }


def normalize_intent_for_lock(
    tool_name: str, tool_args: dict[str, Any], hass: HomeAssistant | None
) -> dict[str, Any]:
    """
    Normalize lock intents: set domain and service for lock/unlock.

    A call is a lock call when the model declares the `lock` domain, or
    declares none and the name is one Home Assistant's matcher resolves to
    locks only. Never from the letters of the name: "lock" inside "Kitchen
    Clock" or a scene named "Unlock" turned a switch or a scene into a call
    on a door lock (#782).
    """
    if not is_on_off_intent(tool_name):
        return tool_args

    declared = declared_domains(tool_args)
    if declared:
        is_lock = LOCK_DOMAIN in declared
    else:
        is_lock = _name_matches_only(hass, tool_args.get("name"), LOCK_DOMAIN)
    if not is_lock:
        return tool_args

    normalized = {**tool_args, "domain": [LOCK_DOMAIN]}
    if base_tool_name(tool_name) == "HassTurnOff":
        normalized.setdefault("service", "unlock")
    else:
        normalized.setdefault("service", "lock")
    return normalized


# The services Home Assistant's own intent handlers call for a matched
# entity, by its domain (`components/intent/__init__.py`): the on/off intents
# open and close covers and valves, lock and unlock locks, press buttons (and
# refuse to turn one off), and call `turn_on`/`turn_off` on everything else;
# HassSetPosition sets a cover's or a valve's position. The `domain` slot only
# narrows the match, it never picks the service, so the gate must read the
# service from each matched entity.
_ON_OFF_INTENT_SERVICES: dict[str, tuple[str | None, str | None]] = {
    "cover": ("open_cover", "close_cover"),
    "valve": ("open_valve", "close_valve"),
    "lock": ("lock", "unlock"),
    "button": ("press", None),
    "input_button": ("press", None),
}
_SET_POSITION_SERVICES: dict[str, str] = {
    "cover": "set_cover_position",
    "valve": "set_valve_position",
}
_STOP_MOVING_SERVICES: dict[str, str] = {
    "cover": "stop_cover",
    "valve": "stop_valve",
}
SET_POSITION_INTENT = "HassSetPosition"
STOP_MOVING_INTENT = "HassStopMoving"
# The intents that act on covers and valves only; HA refuses any other match.
_COVER_VALVE_INTENTS: dict[str, dict[str, str]] = {
    SET_POSITION_INTENT: _SET_POSITION_SERVICES,
    STOP_MOVING_INTENT: _STOP_MOVING_SERVICES,
}


class IntentServiceCall(NamedTuple):
    """One service call an intent makes: its domain, service and entity."""

    domain: str
    service: str
    entity_id: str | None


class _UnclassifiableSlotError(ValueError):
    """A slot value whose meaning to Home Assistant the gate cannot read."""


def is_actuating_intent(tool_name: str) -> bool:
    """Return True for the intents whose service depends on the target."""
    return is_on_off_intent(tool_name) or (
        base_tool_name(tool_name) in _COVER_VALVE_INTENTS
    )


def _intent_services(tool_name: str, domain: str, entity_id: str | None) -> list[str]:
    """
    Return the services an actuating intent calls on an entity of `domain`.

    A script turned on runs, so a rule written for the script's own service
    (`script.open_garage`) applies to it as well as one for `script.turn_on`.
    """
    if (services := _COVER_VALVE_INTENTS.get(base_tool_name(tool_name))) is not None:
        service = services.get(domain)
        return [service] if service else []
    turns_on = base_tool_name(tool_name) == "HassTurnOn"
    on, off = _ON_OFF_INTENT_SERVICES.get(domain, ("turn_on", "turn_off"))
    service = on if turns_on else off
    if service is None:
        return []
    services = [service]
    if domain == "script" and turns_on and entity_id and "." in entity_id:
        services.append(entity_id.split(".", 1)[1])
    return services


def _intent_calls(
    tool_name: str, domain: str, entity_id: str | None
) -> list[IntentServiceCall]:
    """Return the service calls an actuating intent makes on one entity."""
    return [
        IntentServiceCall(domain, service, entity_id)
        for service in _intent_services(tool_name, domain, entity_id)
    ]


def _slot_text(value: Any) -> str | None:
    """
    Return a slot value as Home Assistant's slot schema reads it.

    HA omits a blank slot and coerces anything else with `cv.string`, which
    turns a number into its text (`floor: 1` is the floor "1") and rejects a
    list or a dict. Reading a number as absent would drop a target HA uses.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, (list, dict)):
        raise _UnclassifiableSlotError(value)
    return str(value)


def _text_list(value: Any) -> list[str]:
    """Return a list slot (`domain`, `device_class`) as lowercase text."""
    values = value if isinstance(value, list) else [value]
    texts = [_slot_text(v) for v in values]
    return [t.strip().lower() for t in texts if t]


def intent_service_calls(
    hass: HomeAssistant | None, tool_name: str, tool_args: Mapping[str, Any]
) -> list[IntentServiceCall] | None:
    """
    Return the service calls an actuating intent will make, one per entity.

    Matched with Home Assistant's own `async_match_targets` on the payload the
    call is sent as (`minimal_payload_for_domain`), with the slot values read
    the way HA's slot schema reads them, so the gate checks what HA will act
    on rather than what the model wrote: a cover opened by name alone, a
    garage door named only by its entity id, every device in an area. The
    match ignores Assist exposure and allows duplicate names, so it finds at
    least the entities HA will act on. Returns None when it cannot tell: no
    `hass`, a slot shape it cannot read, or a matcher that raised. The gate
    then treats the call as critical, or with no `hass` checks the domain and
    entity ids the model gave.
    """
    if hass is None or not is_actuating_intent(tool_name):
        return None
    states = intent_target_states(hass, tool_name, tool_args)
    if states is None:
        return None
    return [
        call
        for state in states
        for call in _intent_calls(tool_name, state.domain, state.entity_id)
    ]


# A timer's slot holding a command the timer runs when it finishes.
START_TIMER_INTENT = "HassStartTimer"
TIMER_COMMAND_SLOT = "conversation_command"
# Home Assistant 2026.12's tool that runs a command after a delay, and the
# namespace Home Assistant gives it.
SCHEDULE_COMMAND_TOOL = "schedule_command"
SCHEDULE_COMMAND_ARG = "command"
_INTENT_NAMESPACE = "intent"


# The timer's tool as Home Assistant names it since 2026.9.
START_TIMER_TOOL = f"{_INTENT_NAMESPACE}{TOOL_NAMESPACE_SEP}{START_TIMER_INTENT}"


def is_builtin_timer_tool(tool_name: str) -> bool:
    """
    Return True for Home Assistant's own start-timer tool.

    Named bare before 2026.9 and in the intent namespace since, with a remote
    server's prefix or not. An intent script of that name
    (`intent_script__HassStartTimer`) is another tool.
    """
    parts = tool_name.split(TOOL_NAMESPACE_SEP)
    return parts[-1] == START_TIMER_INTENT and (
        len(parts) == 1 or parts[-2] == _INTENT_NAMESPACE
    )


def runs_a_command_later(tool_name: str, tool_args: dict[str, Any]) -> bool:
    """
    Return True if the call leaves a command for Home Assistant to run later.

    Home Assistant runs it as a new conversation when the delay ends, on the
    agent the request named. This integration names none, so the command runs
    on Home Assistant's own agent, which this gate never sees. Its words cannot
    be read for what they will do.

    Only Home Assistant's own scheduled-command tool counts (`intent__...`,
    with a remote server's prefix or not): a user's script or another server's
    tool sharing the last part of its name is read as itself. A timer's
    command counts whatever its value: Home Assistant runs 0 or False as the
    text "0" or "False".
    """
    parts = tool_name.split(TOOL_NAMESPACE_SEP)
    if parts[-1] == SCHEDULE_COMMAND_TOOL:
        return len(parts) > 1 and parts[-2] == _INTENT_NAMESPACE
    # An intent script named like the timer is read by what it runs.
    return is_builtin_timer_tool(tool_name) and bool(
        delayed_command_text(tool_name, tool_args)
    )


def delayed_command_text(tool_name: str, tool_args: dict[str, Any]) -> str:
    """Return the command a timer or scheduled command would run, or ""."""
    key = (
        SCHEDULE_COMMAND_ARG
        if base_tool_name(tool_name) == SCHEDULE_COMMAND_TOOL
        else TIMER_COMMAND_SLOT
    )
    value = tool_args.get(key)
    return "" if value is None else str(value).strip()


async def command_sets_its_own_delay(
    hass: HomeAssistant,
    command: str,
    *,
    language: str | None,
    device_id: str | None,
) -> bool:
    """
    Return True if Home Assistant's own agent reads `command` as a delayed one.

    A delayed command runs on that agent when the delay ends. A command that
    still names its delay ("unlock the playroom door in one minute") starts a
    second timer there carrying the rest of the command, so the action comes
    twice as late. Field test 2026-11-27: the unlock asked for in one minute
    came after two. A command that starts a plain timer ("start a five-minute
    timer") rings once and is a request of its own, so only a timer that
    carries a command counts. The command is read as Home Assistant runs it:
    by its own agent, in the request's language, sentence triggers first (a
    user's trigger runs instead of the built-in sentence).

    Home Assistant runs the command on its own agent because this integration
    names none in its LLM context (see TODOS.md, "Naming this agent in the
    LLM context"); if it ever names itself, this must read the
    command as that agent will.

    It only decides whether the model is asked to drop the delay: anything
    that fails here answers False, and the call goes on to the PIN gate. The
    first failure is logged as a warning, since the doubled delay is back.
    """
    from homeassistant.components.conversation import (  # noqa: PLC0415
        ConversationInput,
        async_get_agent,
    )
    from homeassistant.components.conversation.default_agent import (  # noqa: PLC0415
        DefaultAgent,
    )
    from homeassistant.core import Context  # noqa: PLC0415

    global _DELAY_CHECK_WARNED  # noqa: PLW0603 - warn once per process

    if not command:
        return False
    try:
        agent = async_get_agent(hass, None)
        if not isinstance(agent, DefaultAgent):
            return False
        user_input = ConversationInput(
            text=command,
            context=Context(),
            conversation_id=None,
            device_id=device_id,
            satellite_id=None,
            language=language or hass.config.language,
            agent_id=agent.entity_id,
        )
        # Only matches: the trigger's actions run when the command is handled.
        if await agent.async_recognize_sentence_trigger(user_input) is not None:
            return False
        results = await _recognize_intents(agent, user_input)
    except Exception:  # advisory only: the PIN gate still holds the call
        if not _DELAY_CHECK_WARNED:
            _DELAY_CHECK_WARNED = True
            LOGGER.warning(
                "Could not check whether a delayed command names its own "
                "delay; such a command may run late",
                exc_info=True,
            )
        return False
    return any(
        getattr(result.intent, "name", None) == START_TIMER_INTENT
        and TIMER_COMMAND_SLOT in (getattr(result, "entities", None) or {})
        for result in results
    )


async def _recognize_intents(agent: Any, user_input: Any) -> list[Any]:
    """
    Return the intents Home Assistant's own agent may run for `user_input`.

    Home Assistant 2026.12 returns the candidates it tries in order
    (`async_recognize_intents`); before, one result or None
    (`async_recognize_intent`). Any candidate counts: one read as a timer that
    carries a command only asks the model to take the delay out of the
    command, which never harms it.
    """
    if (recognize_all := getattr(agent, "async_recognize_intents", None)) is not None:
        return list(await recognize_all(user_input))
    result = await agent.async_recognize_intent(user_input)
    return [] if result is None else [result]


# The first failure of `command_sets_its_own_delay` is warned about, once.
_DELAY_CHECK_WARNED = False


_DELAY_UNITS = (("hours", 3600), ("minutes", 60), ("seconds", 1))


def delayed_command_delay(tool_args: dict[str, Any]) -> str:
    """
    Return when a delayed command runs, as H:MM:SS, or "" if it cannot be read.

    The model picks the delay, so the line the PIN approves names it. Any
    value that is not a whole number of zero or more leaves it unread.
    """
    total = 0
    given = False
    for key, seconds in _DELAY_UNITS:
        value = tool_args.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int | str):
            return ""
        try:
            amount = int(value)
        except ValueError:
            return ""
        if amount < 0:
            return ""
        total += amount * seconds
        given = True
    if not given:
        return ""
    hours, rest = divmod(total, 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}"


# Intents that only read, list or time things: the gate leaves them alone.
# Every other intent that is not an on/off or cover intent is a device
# intent: a template entity behind one runs action scripts of its own, which
# the gate opens (#780). An intent Home Assistant adds later is checked, not
# passed.
READ_ONLY_INTENTS = frozenset(
    {
        "HassGetState",
        "HassGetWeather",
        "HassGetCurrentDate",
        "HassGetCurrentTime",
        "HassClimateGetTemperature",
        "HassNevermind",
        "HassRespond",
        "HassBroadcast",
        "HassStartTimer",
        "HassCancelTimer",
        "HassCancelAllTimers",
        "HassIncreaseTimer",
        "HassDecreaseTimer",
        "HassPauseTimer",
        "HassUnpauseTimer",
        "HassTimerStatus",
        "HassListAddItem",
        "HassListCompleteItem",
        "HassListRemoveItem",
        "HassShoppingListAddItem",
        "HassShoppingListCompleteItem",
        "HassShoppingListLastItems",
    }
)
# The domain Home Assistant's handler limits each device intent to, so a
# call naming no device ("set brightness to 50%") is matched against those
# devices, as HA will act on them.
_DEVICE_INTENT_DOMAINS: dict[str, str] = {
    "HassLightSet": "light",
    "HassFanSetSpeed": "fan",
    "HassClimateSetTemperature": "climate",
    "HassVacuumStart": "vacuum",
    "HassVacuumReturnToBase": "vacuum",
    "HassVacuumCleanArea": "vacuum",
    "HassSetVolume": "media_player",
    "HassSetVolumeRelative": "media_player",
    "HassMediaPause": "media_player",
    "HassMediaUnpause": "media_player",
    "HassMediaNext": "media_player",
    "HassMediaPrevious": "media_player",
    "HassMediaPlayerMute": "media_player",
    "HassMediaPlayerUnmute": "media_player",
    "HassMediaSearchAndPlay": "media_player",
    "HassLawnMowerStartMowing": "lawn_mower",
    "HassLawnMowerDock": "lawn_mower",
    "HassHumidifierSetpoint": "humidifier",
    "HassHumidifierMode": "humidifier",
}


def is_device_intent(tool_name: str) -> bool:
    """Return True for an intent that acts on devices, beyond on/off and covers."""
    base = base_tool_name(tool_name)
    return (
        base.startswith("Hass")
        and base not in READ_ONLY_INTENTS
        and not is_actuating_intent(tool_name)
    )


def intent_target_states(
    hass: HomeAssistant, tool_name: str, tool_args: Mapping[str, Any]
) -> list[State] | None:
    """
    Return the states an intent's targets match, as HA's matcher finds them.

    None when the gate cannot tell (a slot it cannot read, a matcher that
    raised); empty when nothing matches or the call names no target.
    """
    payload = minimal_payload_for_domain(dict(tool_args), tool_name)
    try:
        name = _slot_text(payload.get("name"))
        area = _slot_text(payload.get("area"))
        floor = _slot_text(payload.get("floor"))
        domains = _text_list(payload.get("domain"))
        device_classes = _text_list(payload.get("device_class"))
    except _UnclassifiableSlotError:
        return None
    if not is_actuating_intent(tool_name) and not domains:
        domain = _DEVICE_INTENT_DOMAINS.get(base_tool_name(tool_name))
        if domain is None and not (name or area or floor):
            return None  # an intent the gate does not know, aimed at no device
        domains = [domain] if domain else []
    if name == INTENT_NAME_ALL:
        # HA's own comparison: exact, so " all " stays a name it looks up.
        name = None
    # No domains are added for the cover/valve intents: HA adds none, so a
    # call with no target is refused there, and a light it matches has no
    # service in `_intent_services`.
    constraints = intent.MatchTargetsConstraints(
        name=name,
        area_name=area,
        floor_name=floor,
        domains=domains or None,
        device_classes=device_classes or None,
        allow_duplicate_names=True,
    )
    if not constraints.has_constraints:
        # HA refuses an intent that would target every device.
        return []
    try:
        result = intent.async_match_targets(hass, constraints)
    except Exception:
        LOGGER.warning("Could not match the targets of %s", tool_name, exc_info=True)
        return None
    if not result.is_match:
        return []
    return list(result.states)


def declared_intent_service_calls(
    tool_name: str, tool_args: Mapping[str, Any]
) -> list[IntentServiceCall] | None:
    """
    Return the service calls an actuating intent declares, without `hass`.

    From the domain slot, or the domain of the entity ids the model gave.
    With no entity id the target is unknown, so the call carries none and
    an `entity_match` rule treats it as matching. None for a slot shape it
    cannot read, which the gate holds.
    """
    if not is_actuating_intent(tool_name):
        return []
    try:
        entity_ids = [
            e
            for e in _text_list(tool_args.get("entity_id"))
            + _text_list(tool_args.get("entity_ids"))
            if "." in e
        ]
        domains = _text_list(tool_args.get("domain"))
    except _UnclassifiableSlotError:
        return None
    calls = [
        call
        for entity_id in entity_ids
        if not domains or entity_id.split(".", 1)[0] in domains
        for call in _intent_calls(tool_name, entity_id.split(".", 1)[0], entity_id)
    ]
    if calls:
        return calls
    return [
        call for domain in domains for call in _intent_calls(tool_name, domain, None)
    ]


# Separator between the API id and the tool name in a composite tool key.
# Shared by `tool_index_key` and `split_tool_index_key` so the join and the
# split can never drift — the options flow round-trips these keys through a
# flat picker value, and a one-sided change would void every stored exclusion.
TOOL_KEY_SEP = "::"

# Cap for any single rendered tool string. Long enough for real MCP tool names,
# short enough that one hostile name cannot flood a log line or a form label.
TOOL_TEXT_MAX_LEN = 120


def sanitize_tool_text(text: str, limit: int = TOOL_TEXT_MAX_LEN) -> str:
    """
    Make a remote-controlled tool string safe to render, and bound its length.

    Tool names and API titles arrive from remote MCP servers, so they are
    attacker-controlled text that this integration renders in two places: log
    lines and the options-form exclusion picker.  ``str.isprintable()`` is
    False for exactly the classes that make rendered text lie — C0/C1 controls,
    newlines, zero-width characters, and the bidi overrides (U+202E and
    friends) that reverse the text after them — so replacing every
    non-printable with ``?`` closes log-line forgery and the reordering
    attacks.  ASCII space stays printable, so ordinary names are untouched.

    What this deliberately does **not** do is stop a name whose characters are
    all perfectly printable from *reading* like something else.
    ``list_files (not currently available)`` passes through here unchanged, so
    this function alone cannot keep remote text from imitating a trust marker
    it is concatenated with; the picker's own ``_label_text`` in
    ``config_flow.py`` is what does that.  Treat this as making remote text
    safe to *render*, not safe to *concatenate with trusted text*.

    Single definition on purpose: a second copy would drift from this one, and
    a renderer that forgot to sanitize is exactly the hole this closes.

    The cap is applied *before* the per-character pass, not after. The
    transform is one character in, one character out, so the two orders return
    byte-identical strings — but capping afterwards would run the Python-level
    generator across the whole input first, which is unbounded in the length of
    text a remote server chose. A multi-megabyte tool name costs ~132ms of
    event-loop block that way against ~0.05ms this way, which is the difference
    between a cap that bounds rendering and a cap that only bounds the result.
    """
    # Fast path: one C-level scan, and it is what virtually every real tool
    # name hits, so the common case never enters the generator at all.
    if len(text) <= limit and text.isprintable():
        return text
    return "".join(ch if ch.isprintable() else "?" for ch in text[:limit])


def tool_index_key(api_id: str, name: str) -> str:
    """
    Composite tool-index store key.

    Single definition on purpose: the per-turn top-up compares live keys
    against cached hashes, so any drift between the key spelling used for
    discovery writes and the one used for the live-set comparison would make
    a key permanently "missing" and re-fire the top-up every turn.
    """
    return f"{api_id}{TOOL_KEY_SEP}{name}"


def split_tool_index_key(key: str) -> tuple[str, str] | None:
    """
    Split a composite tool key back into ``(api_id, tool_name)``.

    Returns ``None`` for anything that is not a well-formed key.  Splits on the
    *first* separator: registered API ids never contain ``::`` (Home Assistant
    builds them from a domain or a config-entry id), while a remote MCP server
    is free to name a tool anything at all.
    """
    api_id, sep, name = key.partition(TOOL_KEY_SEP)
    if not sep or not api_id or not name:
        return None
    return api_id, name


_SCHEMA_ERRORS = (
    AttributeError,
    TypeError,
    ValueError,
    PydanticInvalidForJsonSchema,
)

_EMPTY_SCHEMA = "{}"

# Memo of the extracted schema string, keyed by tool identity.  ``BaseTool`` is
# a Pydantic model, so it is neither hashable nor usable as a WeakKeyDictionary
# key -- hence id() plus a weakref that proves the id still names the object it
# was recorded for.  Without that proof a freed tool's recycled id would serve
# a stale schema to whatever object landed on the address next.
_schema_memo: dict[int, tuple[weakref.ReferenceType[Any], str]] = {}


def _drop_schema_memo(key: int, dead: weakref.ReferenceType[Any]) -> None:
    """Evict a memo entry once its tool is collected."""
    # The local tools are singletons, so in practice nothing is ever evicted.
    # This exists so the memo cannot become a leak if per-turn tool objects
    # (an MCP set rebuilt each turn) are ever routed through here: the weakref
    # would die while its dict entry lived on forever.  Guarded on identity so
    # a late callback cannot delete the entry of a live tool that has already
    # claimed the recycled id.
    if _schema_memo.get(key, (None, ""))[0] is dead:
        del _schema_memo[key]


def _dump_json_schema(schema_obj: Any) -> str:
    """Serialize a dict or Pydantic model to a JSON-schema string."""
    if isinstance(schema_obj, dict):
        try:
            return json.dumps(schema_obj, sort_keys=True)
        except (TypeError, ValueError):
            return _EMPTY_SCHEMA
    try:
        model_json_schema = getattr(schema_obj, "model_json_schema", None)
        if callable(model_json_schema):
            dumped = model_json_schema()
            if isinstance(dumped, dict):
                return json.dumps(dumped, sort_keys=True)
        schema_func = getattr(schema_obj, "schema", None)
        if callable(schema_func):
            dumped = schema_func()
            if isinstance(dumped, dict):
                return json.dumps(dumped, sort_keys=True)
    except _SCHEMA_ERRORS:
        return _EMPTY_SCHEMA
    return _EMPTY_SCHEMA


def _extract_tool_parameters_json(lc_tool: Any) -> str:
    """Extract the model-facing schema string for one tool (uncached)."""
    # getattr() evaluates tool_call_schema, which is a *computed* property --
    # it runs get_input_schema() + _create_subset_model() on every access -- so
    # the access itself has to sit inside the guard, not just the serialization.
    # Its default only swallows AttributeError; anything else the property
    # raises would otherwise escape into _get_fallback_tools(), which has no
    # guard of its own and would lose every tool in the turn over one bad
    # schema instead of just that tool's parameters.
    try:
        tool_call_schema = getattr(lc_tool, "tool_call_schema", None)
        if tool_call_schema is not None:
            return _dump_json_schema(tool_call_schema)
        args_schema = getattr(lc_tool, "args_schema", None)
        if args_schema is not None:
            return _dump_json_schema(args_schema)
    except _SCHEMA_ERRORS:
        return _EMPTY_SCHEMA
    return _EMPTY_SCHEMA


def langchain_tool_parameters_json(lc_tool: Any) -> str:
    """
    Return the model-facing JSON schema for a LangChain tool.

    Prefers ``tool_call_schema``, which excludes ``InjectedToolArg`` /
    ``InjectedStore`` fields (``config``, ``store``, ``BaseStore``) that must
    not be shown to the model and cannot be serialized. ``args_schema`` is
    used only when ``tool_call_schema`` is absent, so a failed injected-arg
    schema never falls through to ``args_schema.schema()``.

    Memoized per tool object because ``tool_call_schema`` is an *uncached*
    property that rebuilds a Pydantic subset model on every read -- ~2.9x the
    cost of the ``args_schema.schema()`` call it replaces (16.4ms against
    5.7ms for the ten local tools).  ``_get_fallback_tools()`` runs once per
    always-included tool on ``_get_tool_by_name()``'s miss path, so that delta
    is multiplied by up to ``TOOL_INCLUSIONS_MAX_PER_TURN`` on the very path
    that already exists because rebuilding local schemas per lookup is
    wasteful.  The local tools are module-level singletons with static
    schemas, so one extraction per object is all that is ever needed.

    An empty ``{}`` is returned -- and logged -- when no schema can be
    extracted.  The log line matters: ``{}`` is indistinguishable downstream
    from a tool that genuinely takes no arguments (``_format_and_dedupe_tools``
    normalizes it to ``{"type": "object", "properties": {}}``), which is
    exactly how ``upsert_memory`` and ``confirm_sensitive_action`` were
    silently advertised to the model as argument-free on the fallback path.
    """
    key = id(lc_tool)
    cached = _schema_memo.get(key)
    if cached is not None and cached[0]() is lc_tool:
        return cached[1]

    params = _extract_tool_parameters_json(lc_tool)
    if params == _EMPTY_SCHEMA:
        LOGGER.warning(
            "No JSON schema could be extracted for tool %s; it will be offered "
            "to the model with no parameters",
            sanitize_tool_text(str(getattr(lc_tool, "name", "?")), limit=200),
        )

    # Not weak-referenceable: correctness does not depend on the memo, so a
    # tool that cannot be tracked simply pays the extraction cost every time.
    with contextlib.suppress(TypeError):
        _schema_memo[key] = (
            weakref.ref(lc_tool, partial(_drop_schema_memo, key)),
            params,
        )
    return params


def format_tool(
    tool: llm.Tool, custom_serializer: Callable[[Any], Any] | None
) -> dict[str, Any]:
    """Format Home Assistant LLM tools to be compatible with OpenAI format."""
    tool_spec = {
        "name": tool.name,
        "parameters": safe_convert(
            tool.parameters, custom_serializer=custom_serializer
        ),
    }
    if tool.description:
        tool_spec["description"] = tool.description
    return {"type": "function", "function": tool_spec}


def is_actuation_tool(name: str) -> bool:
    """Check if a tool name indicates an actuation tool."""
    # The prefixes below name HA *intents* ("HassTurn...", "HassLight..."), so
    # they must be matched against the base name -- HA's namespaced tool names
    # ("light__HassLightSet") start with the domain, not the intent.
    name_lower = base_tool_name(name).lower()
    # Check exact matches first (greedy check for specific tools)
    if name_lower in {t.lower() for t in ACTUATION_LANGCHAIN_TOOLS}:
        return True
    # Check prefix matches for provider tools
    return any(name_lower.startswith(p.lower()) for p in ACTUATION_TOOL_PREFIXES)
