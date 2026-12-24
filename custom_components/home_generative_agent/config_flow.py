"""Config flow for Home Generative Agent integration."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import voluptuous as vol
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    OptionsFlow,
    OptionsFlowWithReload,
)
from homeassistant.const import (
    CONF_LLM_HASS_API,
)
from homeassistant.core import callback
from homeassistant.helpers import llm
from homeassistant.helpers.selector import (
    BooleanSelector,
    ConstantSelector,
    ConstantSelectorConfig,
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)

from .agent.helpers import (
    TOOL_KEY_SEP,
    active_llm_api_ids,
    admin_only_selection,
    api_id_is_form_representable,
    base_tool_name,
    is_tool_excluded,
    llm_api_requires_admin,
    normalize_api_tool_map,
    normalize_llm_api_value,
    normalize_pin,
    sanitize_tool_text,
    split_tool_index_key,
    tool_index_key,
)
from .const import (
    CONF_CRITICAL_ACTION_PIN,
    CONF_CRITICAL_ACTION_PIN_ENABLED,
    CONF_CRITICAL_ACTION_PIN_HASH,
    CONF_CRITICAL_ACTION_PIN_SALT,
    CONF_FACE_API_URL,
    CONF_FACE_RECOGNITION,
    CONF_MANAGE_CONTEXT_WITH_TOKENS,
    CONF_MAX_MESSAGES_IN_CONTEXT,
    CONF_MAX_TOKENS_IN_CONTEXT,
    CONF_MEMORY_MAX_PER_PERSON,
    CONF_NOTIFY_SERVICE,
    CONF_PROMPT,
    CONF_SCHEMA_FIRST_YAML,
    CONF_SPEAKER_SENSORS,
    CONF_STT_HALLUCINATION_EXACT_PATTERNS,
    CONF_STT_HALLUCINATION_PATTERNS,
    CONF_TOOL_EXCLUSIONS,
    CONF_TOOL_INCLUSIONS,
    CONF_TOOL_RELEVANCE_THRESHOLD,
    CONF_TOOL_RETRIEVAL_LIMIT,
    CONF_VIDEO_ANALYZER_EVENT_RECORDING_ENABLED,
    CONF_VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_S,
    CONF_VIDEO_ANALYZER_MODE,
    CONF_VIDEO_ANALYZER_MOTION_CAMERA_MAP,
    CONF_VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_S,
    CONF_VIDEO_ANALYZER_RECORDING_MAX_FRAMES,
    CONF_VIDEO_ANALYZER_UNIQUENESS_ENABLED,
    CONF_VLM_PROMPT_EXTRA,
    CONF_VLM_RESPONSE_LANGUAGE,
    CONF_VOICE_TOOL_ACK,
    CONF_VOICE_TOOL_ACK_TIMING,
    CONF_VOXPRINT_WAIT,
    CONFIG_ENTRY_MINOR_VERSION,
    CONFIG_ENTRY_VERSION,
    CRITICAL_PIN_MAX_LEN,
    CRITICAL_PIN_MIN_LEN,
    DOMAIN,
    RECOMMENDED_FACE_RECOGNITION,
    RECOMMENDED_MANAGE_CONTEXT_WITH_TOKENS,
    RECOMMENDED_MAX_MESSAGES_IN_CONTEXT,
    RECOMMENDED_MAX_TOKENS_IN_CONTEXT,
    RECOMMENDED_MEMORY_MAX_PER_PERSON,
    RECOMMENDED_TOOL_RELEVANCE_THRESHOLD,
    RECOMMENDED_TOOL_RETRIEVAL_LIMIT,
    RECOMMENDED_VIDEO_ANALYZER_EVENT_RECORDING_ENABLED,
    RECOMMENDED_VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_S,
    RECOMMENDED_VIDEO_ANALYZER_MODE,
    RECOMMENDED_VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_S,
    RECOMMENDED_VIDEO_ANALYZER_RECORDING_MAX_FRAMES,
    RECOMMENDED_VIDEO_ANALYZER_UNIQUENESS_ENABLED,
    RECOMMENDED_VLM_PROMPT_EXTRA,
    RECOMMENDED_VLM_RESPONSE_LANGUAGE,
    RECOMMENDED_VOICE_ACK_TIMING,
    SUBENTRY_TYPE_FEATURE,
    SUBENTRY_TYPE_MODEL_PROVIDER,
    SUBENTRY_TYPE_SENTINEL,
    SUBENTRY_TYPE_STT_PROVIDER,
    SUBENTRY_TYPE_TTS_PROVIDER,
    VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_MAX_S,
    VIDEO_ANALYZER_MODE_ALWAYS_NOTIFY,
    VIDEO_ANALYZER_MODE_DISABLE,
    VIDEO_ANALYZER_MODE_NOTIFY_ON_ANOMALY,
    VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_MAX_S,
    VIDEO_ANALYZER_RECORDING_MAX_FRAMES_MAX,
    VOICE_ACK_TIMINGS,
)
from .core.utils import (
    CannotConnectError,
    ensure_http_url,
    hash_pin,
    list_mobile_notify_services,
    validate_face_api_url,
)
from .flows.feature_subentry_flow import FeatureSubentryFlow
from .flows.model_provider_subentry_flow import ModelProviderSubentryFlow
from .flows.sentinel_subentry_flow import SentinelSubentryFlow
from .flows.stt_provider_subentry_flow import SttProviderSubentryFlow
from .flows.tts_provider_subentry_flow import TtsProviderSubentryFlow

if TYPE_CHECKING:
    from collections.abc import Mapping

    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.typing import VolDictType

LOGGER = logging.getLogger(__name__)

_CONF_STT_FILTERS_SECTION = "stt_filters_section"

# `conversation.DOMAIN`, spelled out rather than imported: pulling
# `homeassistant.components.conversation` into the config flow drags in hassil
# and the whole intent stack for a single string.  It must keep matching the
# assistant the conversation entity indexes tools under (`conversation.py`), or
# the exclusion picker would list a different tool set than the agent loads.
_CONVERSATION_DOMAIN = "conversation"

DEFAULT_OPTIONS = {
    CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
    CONF_PROMPT: llm.DEFAULT_INSTRUCTIONS_PROMPT,
    CONF_SCHEMA_FIRST_YAML: False,
    CONF_CRITICAL_ACTION_PIN_ENABLED: False,
    CONF_VIDEO_ANALYZER_MODE: RECOMMENDED_VIDEO_ANALYZER_MODE,
    CONF_VIDEO_ANALYZER_UNIQUENESS_ENABLED: (
        RECOMMENDED_VIDEO_ANALYZER_UNIQUENESS_ENABLED
    ),
    CONF_VIDEO_ANALYZER_EVENT_RECORDING_ENABLED: (
        RECOMMENDED_VIDEO_ANALYZER_EVENT_RECORDING_ENABLED
    ),
    CONF_VIDEO_ANALYZER_RECORDING_MAX_FRAMES: (
        RECOMMENDED_VIDEO_ANALYZER_RECORDING_MAX_FRAMES
    ),
    CONF_FACE_RECOGNITION: RECOMMENDED_FACE_RECOGNITION,
    CONF_MANAGE_CONTEXT_WITH_TOKENS: RECOMMENDED_MANAGE_CONTEXT_WITH_TOKENS,
    CONF_MAX_TOKENS_IN_CONTEXT: RECOMMENDED_MAX_TOKENS_IN_CONTEXT,
    CONF_MAX_MESSAGES_IN_CONTEXT: RECOMMENDED_MAX_MESSAGES_IN_CONTEXT,
    CONF_TOOL_RETRIEVAL_LIMIT: RECOMMENDED_TOOL_RETRIEVAL_LIMIT,
    CONF_TOOL_RELEVANCE_THRESHOLD: RECOMMENDED_TOOL_RELEVANCE_THRESHOLD,
}

# ---------------------------
# Helpers
# ---------------------------


def _get_str(src: Mapping[str, Any], key: str) -> str:
    """Get a trimmed string from a mapping (missing -> '')."""
    return str(src.get(key, "") or "").strip()


def _patterns_as_text(raw: Any) -> str:
    """Render list/string pattern options as one pattern per line."""
    if isinstance(raw, list):
        return "\n".join(str(item).strip() for item in raw if str(item).strip())
    if isinstance(raw, str):
        return raw
    return ""


def _map_as_text(raw: Any) -> str:
    """Render a dict as 'key: value' lines for display in a text area."""
    if isinstance(raw, dict):
        return "\n".join(f"{k}: {v}" for k, v in raw.items() if k and v)
    if isinstance(raw, str):
        return raw
    return ""


def _text_as_map(text: str) -> dict[str, str]:
    """Parse 'key: value' lines into a dict; silently skips malformed lines."""
    result: dict[str, str] = {}
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or ":" not in stripped:
            continue
        key, _, value = stripped.partition(":")
        key = key.strip()
        value = value.strip()
        if key and value:
            result[key] = value
    return result


def _tool_map_as_list(raw: Any) -> list[str]:
    """
    Render a stored ``{api_id: [name]}`` tool map as flat picker values.

    Shared by the excluded-tools and always-included-tools fields, which store
    the identical shape. Also accepts the flat list itself, because a form
    re-render after a validation error sees the raw ``user_input`` value, not
    the parsed one -- the same dual-shape contract ``_map_as_text`` has.
    """
    if isinstance(raw, list):
        return [value for value in raw if isinstance(value, str) and value]
    # Unrepresentable api ids are withheld from the picker entirely rather than
    # rendered and mis-parsed on the way back: flattening "a::b" + "t" yields
    # "a::b::t", which regroups onto api "a" with tool "b::t" and silently
    # disables the stored selection. `_parse_tool_picker` merges them back
    # from storage on submit, since the submitted list cannot carry them.
    return sorted(
        tool_index_key(api_id, name)
        for api_id, names in normalize_api_tool_map(raw).items()
        if api_id_is_form_representable(api_id)
        for name in names
    )


def _list_as_tool_map(values: list[Any]) -> dict[str, list[str]]:
    """Group flat picker values back into the stored ``{api_id: [name]}`` map."""
    grouped: dict[str, list[str]] = {}
    for value in values:
        if not isinstance(value, str):
            continue
        if (parts := split_tool_index_key(value)) is None:
            continue
        api_id, name = parts
        grouped.setdefault(api_id, []).append(name)
    return normalize_api_tool_map(grouped)


# Suffixes marking a stored selection whose tool is not in the live list. They
# are distinct on purpose -- see the three-state comment in
# `_stale_selection_choices`. Named so the wording lives in one place: the
# tests import these rather than re-spelling them.
_SUFFIX_NOT_SELECTED = " (API not selected)"
_SUFFIX_NOT_AVAILABLE = " (not currently available)"
# A stored exclusion with no ``__`` that is not itself listed but still
# excludes a listed tool by its base name, and the note on that tool -- see
# `_exclusion_choices`. ``{name}`` is the stored name, already defanged.
_SUFFIX_STILL_EXCLUDING = " (not listed, still excluding)"
_NOTE_EXCLUDED_BY = " (excluded by {name})"
# The notes for a stored always-included name -- see `_inclusion_choices`. They
# state a name match and nothing about a turn, which can go another way.
# ``{name}`` is the matching tool or the stored name, already defanged.
_SUFFIX_MATCHES = " (not listed, matches {name})"
_NOTE_MATCHES = " (matches {name})"
_NOTE_MATCHED_BY = " (matched by {name})"


def _label_text(text: str) -> str:
    """
    Sanitize remote text for a picker label and disarm the marker vocabulary.

    ``sanitize_tool_text`` stops text that lies structurally (controls, bidi
    overrides). It cannot stop text that lies *lexically*: every character of
    ``list_files (not currently available)`` is printable, so a server may name
    a tool that and produce a label byte-identical to a genuinely-missing
    tool's. That is a deception aimed squarely at this control -- an operator
    scanning the picker to switch off a dangerous tool sees it already marked
    inactive and moves on, while the tool is live and bound.

    The markers are parenthesised, and the remote half of the label has no
    legitimate need for parentheses (MCP tool names are identifiers), so
    rewriting them to square brackets makes the real suffix unreproducible
    while leaving such a name readable: ``list_files (not currently
    available)`` renders as ``list_files [not currently available]``, which no
    longer imitates the trusted marker. Deliberately ASCII rather than the
    fullwidth lookalikes -- answering a spoofing attack with visually
    confusable characters just moves the deception somewhere else.
    """
    return sanitize_tool_text(text).replace("(", "[").replace(")", "]")


def _tool_choice(
    api_name: str, tool_name: str, value: str, *, suffix: str
) -> SelectOptionDict:
    """
    Build one excluded-tools picker option.

    Single definition so the sanitize-the-label / never-touch-the-value
    invariant cannot drift between the live and stored branches: the label is
    remote-controlled text and is defanged before display, while the value must
    stay byte-identical to the real tool name or the exclusion it encodes would
    silently stop matching at runtime.  The suffix is trusted text appended
    *after* both remote halves have been through ``_label_text``, so it is the
    only parenthesised run this function puts in a label.
    ``_exclusion_choices`` may then swap it or add one trusted note of its
    own, whose remote half goes through ``_label_text`` as well.
    """
    return SelectOptionDict(
        label=f"{_label_text(api_name)}: {_label_text(tool_name)}{suffix}",
        value=value,
    )


async def _live_tool_choices(
    hass: HomeAssistant,
    selected_apis: list[str],
    indexed_keys: set[str] | None = None,
) -> tuple[list[SelectOptionDict], set[str], dict[str, str], set[str]]:
    """
    Enumerate the live tool choices shared by both tool pickers.

    Both the excluded-tools and the always-included-tools pickers list the
    same universe -- every tool of every selected API -- so the enumeration
    runs once and each picker appends its own stale stored selections via
    ``_stale_selection_choices``. (For the Assist API, enumerating means
    sorting every exposed state plus a registry sweep; doing it once per
    picker would double that on every form open.) Returns the choices, the
    set of composite values already offered, the api id -> display name
    map, which the stale pass needs to label what it re-adds, and the subset
    of offered values an API listed just now (the rest come from the tool
    index and may be gone, or belong to a device or an admin turn).

    Enumeration is per API and failures are isolated: one unreachable MCP
    server -- or one malformed tool descriptor from an otherwise healthy one --
    must not empty the whole picker, let alone stop the options form opening.
    Whatever cannot be enumerated here is re-added per picker from its
    *stored* selection by ``_stale_selection_choices``, which carries the
    rationale for why dropping a stored value is never acceptable.
    """
    llm_context = llm.LLMContext(
        platform=DOMAIN,
        context=None,
        language=hass.config.language,
        assistant=_CONVERSATION_DOMAIN,
        device_id=None,
    )
    registered = llm.async_get_apis(hass)
    api_names = {api.id: api.name for api in registered}
    # Home Assistant lists an admin-only API's tools for an admin's turn only,
    # and the form has no user to give it. Its choices come from the tool
    # index below, once an admin's turn has loaded it (#918).
    admin_api_ids = {api.id for api in registered if llm_api_requires_admin(api)}
    selected_set = set(selected_apis)

    choices: list[SelectOptionDict] = []
    seen: set[str] = set()
    # dict.fromkeys, not set(): a repeated api id would otherwise re-run the
    # whole enumeration, and for the Assist API that means a second sort of
    # every state plus a second registry sweep. Order is preserved so the
    # picker still groups by the user's own API order.
    for api_id in dict.fromkeys(selected_apis):
        if not api_id_is_form_representable(api_id):
            # Offering this would mint a picker value that regroups onto a
            # DIFFERENT api id on save ("a::b" + "t" -> "a" + "b::t"), storing
            # an exclusion that matches nothing while the form reports success.
            # Refuse at the boundary rather than store a lie.
            LOGGER.warning(
                "Not offering tools of LLM API id %r in the tool pickers: ids "
                "containing %r cannot round-trip through the options form",
                api_id,
                TOOL_KEY_SEP,
            )
            continue
        if api_id in admin_api_ids:
            continue
        try:
            instance = await llm.async_get_api(hass, api_id, llm_context)
            tools = list(instance.tools or [])
        except Exception as err:  # noqa: BLE001
            # `err` carries remote text for an MCP API (HTTP body, JSON-RPC
            # error message), so it is a log-line forgery sink like the tool
            # names beside it -- a message containing a newline writes
            # attacker-chosen WARNING records into the HA log.
            LOGGER.warning(
                "Could not list tools of LLM API %s for the tool pickers: %s",
                api_id,
                sanitize_tool_text(str(err), limit=200),
            )
            continue
        # A tool descriptor is remote data, so its `.name` is not guaranteed to
        # be a string. Sorting a mixed list raises TypeError, and this loop sits
        # outside the try above -- unguarded, one malformed descriptor from one
        # server takes down the whole options form, not just the picker (issue
        # #568's unopenable-form class). Drop the bad entries and keep that
        # server's good tools rather than losing the server to one bad name.
        named = [
            tool
            for tool in tools
            if isinstance(getattr(tool, "name", None), str) and tool.name
        ]
        if len(named) != len(tools):
            LOGGER.warning(
                "LLM API %s advertised %d tool(s) with an unusable name; "
                "they are omitted from the tool pickers",
                api_id,
                len(tools) - len(named),
            )
        api_name = api_names.get(api_id, api_id)
        for tool in sorted(named, key=lambda tool: tool.name):
            value = tool_index_key(api_id, tool.name)
            if value in seen:
                continue
            seen.add(value)
            choices.append(_tool_choice(api_name, tool.name, value, suffix=""))
    enumerated = set(seen)

    # Device-gated tools. Home Assistant exposes some Assist tools only when
    # the requesting device supports them -- the timer intents are gated on
    # `llm_context.device_id is not None` (components/intent/llm.py) -- and an
    # options form has no device, so enumerating above can never see them. They
    # are still bound on every voice-satellite turn, so without this the user
    # cannot switch them off at all and the picker quietly under-reports what
    # the agent can call. The tool index is the compensating source: its keys
    # already carry whatever the per-turn top-up discovered from real devices,
    # in exactly this composite-key form.
    #
    # Caveat, accepted: index rows are never evicted (see the tool-index
    # hygiene entry in TODOS.md), so a tool a server has since dropped can
    # linger here and render as though it were live. Excluding one is a
    # harmless no-op, which is why this is worth less than the timer intents it
    # buys -- but it is the reason these are unioned in rather than trusted as
    # the authoritative list.
    for key in sorted(indexed_keys or ()):
        if key in seen:
            continue
        parts = split_tool_index_key(key)
        if parts is None:
            continue
        api_id, tool_name = parts
        if api_id not in selected_set or not api_id_is_form_representable(api_id):
            continue
        seen.add(key)
        choices.append(
            _tool_choice(api_names.get(api_id, api_id), tool_name, key, suffix="")
        )

    return choices, seen, api_names, enumerated


def _stale_selection_choices(
    selected_values: list[str],
    seen: set[str],
    api_names: dict[str, str],
    selected_set: set[str],
) -> list[SelectOptionDict]:
    """
    Build labelled options for stored selections the live enumeration missed.

    One picker's worth: called once per picker with that picker's own stored
    values, against the shared ``seen``/``api_names`` from
    ``_live_tool_choices``. ``seen`` is copied, not mutated -- the same base
    set serves both pickers, and a value stale in both must be re-added to
    both or the second one's pre-filled selection fails SelectSelector
    validation on submit (issue #568's unsaveable-form class).
    """
    seen = set(seen)
    choices: list[SelectOptionDict] = []
    for value in selected_values:
        if value in seen:
            continue
        seen.add(value)
        parts = split_tool_index_key(value)
        api_id, tool_name = parts or (value, value)
        # Three states reach this loop, and only two labels are honest:
        #   registered + deselected -> the user turned this API off here
        #   registered + selected   -> enumeration failed, i.e. really unreachable
        #   not registered          -> the API is gone from Home Assistant
        # "Not selected" and "not available" are different facts the user acts
        # on differently: one is undone in this very form, the other means go
        # look at the server. Testing both halves of the condition matters --
        # keying on registration alone would label a selected-but-unreachable
        # server "not selected" and send the user to the wrong place.
        suffix = (
            _SUFFIX_NOT_SELECTED
            if api_id in api_names and api_id not in selected_set
            else _SUFFIX_NOT_AVAILABLE
        )
        choices.append(
            _tool_choice(api_names.get(api_id, api_id), tool_name, value, suffix=suffix)
        )

    return choices


def _exclusion_choices(
    live_choices: list[SelectOptionDict],
    stale_choices: list[SelectOptionDict],
    selected: list[str],
) -> list[SelectOptionDict]:
    """
    Label the Excluded tools options with what a short stored name covers.

    ``is_tool_excluded`` matches a stored name that carries no ``__`` against a
    tool's base name too, so an exclusion saved as ``HassTurnOff`` before Home
    Assistant 2026.9 still excludes ``intent__HassTurnOff``. The picker knew
    only exact names: it showed the stored name as "(not currently available)"
    and the tool it excludes as not excluded (#950).

    Labels only. The pre-filled selection and what a save stores are left
    alone, because the stored short name is wider than any one listed tool: it
    also covers a same-named tool this form cannot list (one a device or an
    admin turn adds) and the tool under its short name if a server goes back to
    it. Swapping it for the listed tool would drop those at the next save.

    The covered tool's label names the stored entry, unless the tool is ticked
    itself, and the stored entry's label says it is still excluding whether or
    not the tool is ticked too. Coverage is the rule ``is_tool_excluded``
    applies: same API, and the stored name is the tool's ``base_tool_name``.

    Exclusions only. A short always-included name is looked up differently
    (``_tool_lookup_targets`` binds the first match, and an exclusion beats
    it), so that picker has its own labels: see ``_inclusion_choices``.
    """
    chosen = set(selected)
    covering: set[str] = set()
    labelled: list[SelectOptionDict] = []
    for choice in live_choices:
        value = choice["value"]
        parts = split_tool_index_key(value)
        short_name = base_tool_name(parts[1]) if parts else ""
        short_key = tool_index_key(parts[0], short_name) if parts else ""
        # Covered by a *different*, shorter stored name: the tool's own name
        # does not count, or every ticked tool would be "covered" by itself.
        if parts is None or short_name == parts[1] or short_key not in chosen:
            labelled.append(choice)
            continue
        covering.add(short_key)
        if value in chosen:
            labelled.append(choice)
            continue
        note = _NOTE_EXCLUDED_BY.format(name=_label_text(short_name))
        labelled.append(SelectOptionDict(label=choice["label"] + note, value=value))

    for choice in stale_choices:
        label = choice["label"]
        if choice["value"] in covering:
            label = label.removesuffix(_SUFFIX_NOT_AVAILABLE) + _SUFFIX_STILL_EXCLUDING
        labelled.append(SelectOptionDict(label=label, value=choice["value"]))
    return labelled


def _inclusion_choices(
    live_choices: list[SelectOptionDict],
    stale_choices: list[SelectOptionDict],
    selected: list[str],
    excluded: list[str],
    enumerated: set[str],
) -> list[SelectOptionDict]:
    """
    Label the Always-included tools options with the tool a short name matches.

    An inclusion saved as ``HassTurnOff`` before Home Assistant 2026.9 still
    adds a tool: ``_tool_lookup_targets`` tries the stored name, then every
    live tool of that API whose ``base_tool_name`` is the stored name, in name
    order. The picker knew only exact names, so it showed the stored name as
    "(not currently available)" beside a plain ``intent__HassTurnOff`` that a
    turn was in fact adding (#950).

    Unlike a short exclusion, which covers every such tool, a short inclusion
    adds one. So one tool is named, the first in name order, on the stored
    entry and on the tool itself unless that tool is ticked. A tool an API
    listed just now (``enumerated``) is preferred over one known only from the
    tool index, which may be gone or belong to a device turn. An exclusion
    beats an inclusion: an excluded tool is passed over, as it is on a turn,
    and so a stored name that is itself excluded matches nothing.

    The notes say "matches", not "includes". A turn normally adds the named
    tool, but not always: the lookup skips a tool with no index row and falls
    back to API order when the index cannot be read, a tool only a device or
    an admin turn has may sort first there, another API's same-named tool can
    shadow it, and only ``TOOL_INCLUSIONS_MAX_PER_TURN`` entries are honoured.
    Exclusions are read as stored when the form opens.

    Labels only, for the reason ``_exclusion_choices`` gives.
    """
    chosen = set(selected)
    excluded_by_api: dict[str, set[str]] = {}
    for value in excluded:
        parts = split_tool_index_key(value)
        if parts:
            excluded_by_api.setdefault(parts[0], set()).add(parts[1])

    # stored composite value -> the listed tool it matches (value, tool name).
    # Sorted with the enumerated tools first, then by name: the first hit wins.
    matched: dict[str, tuple[str, str]] = {}
    live_values = {choice["value"] for choice in live_choices}
    enumerated_apis = {
        parts[0] for value in enumerated if (parts := split_tool_index_key(value))
    }
    for choice in sorted(
        live_choices, key=lambda c: (c["value"] not in enumerated, c["value"])
    ):
        value = choice["value"]
        parts = split_tool_index_key(value)
        if parts is None:
            continue
        api_id, tool_name = parts
        short_name = base_tool_name(tool_name)
        short_key = tool_index_key(api_id, short_name)
        if (
            not short_name
            or short_name == tool_name
            or short_key not in chosen
            or short_key in matched
            # A stored name an API lists is tried first on a turn and is that
            # tool. One known only from the index may be a leftover row, but
            # only where the API was listed: for an API the form could not
            # list (unreachable, admin-only) every row is index-only, and a
            # listed name is taken for the tool it names.
            or short_key in enumerated
            or (short_key in live_values and api_id not in enumerated_apis)
            # Also true when the stored short name is itself excluded.
            or is_tool_excluded(tool_name, excluded_by_api.get(api_id, ()))
        ):
            continue
        matched[short_key] = (value, tool_name)

    matched_by = {
        value: split_tool_index_key(key) for key, (value, _name) in matched.items()
    }

    labelled: list[SelectOptionDict] = []
    for choice in live_choices:
        value = choice["value"]
        note = ""
        if (hit := matched.get(value)) is not None:
            # A stored short name the index still lists.
            note = _NOTE_MATCHES.format(name=_label_text(hit[1]))
        elif (stored := matched_by.get(value)) is not None and value not in chosen:
            note = _NOTE_MATCHED_BY.format(name=_label_text(stored[1]))
        labelled.append(SelectOptionDict(label=choice["label"] + note, value=value))

    for choice in stale_choices:
        label = choice["label"]
        hit = matched.get(choice["value"])
        if hit is not None and label.endswith(_SUFFIX_NOT_AVAILABLE):
            label = label.removesuffix(_SUFFIX_NOT_AVAILABLE) + _SUFFIX_MATCHES.format(
                name=_label_text(hit[1])
            )
        labelled.append(SelectOptionDict(label=label, value=choice["value"]))
    return labelled


def _add_tool_picker(
    schema: VolDictType,
    conf_key: str,
    choices: list[SelectOptionDict],
    selected: list[str],
) -> None:
    """
    Add one tool picker field, or none when there is nothing to list.

    One definition for both pickers so their selector contract cannot drift:
    multiple (the submitted value must be the flat list ``_parse_tool_picker``
    groups), sort=False (grouping by API order is built into the choices), and
    custom_value=False (an unoffered value must fail validation, or free text
    could mint selections that match nothing).
    """
    if not choices:
        return
    schema[
        vol.Optional(
            conf_key,
            description={"suggested_value": selected},
            default=[],
        )
    ] = SelectSelector(
        SelectSelectorConfig(
            options=choices,
            multiple=True,
            mode=SelectSelectorMode.DROPDOWN,
            sort=False,
            custom_value=False,
        )
    )


def _llm_api_selection_error(hass: HomeAssistant, raw: Any) -> str | None:
    """
    Return the error for an LLM API selection that leaves turns with none.

    An empty selection fails every conversation with "No LLM APIs could be
    loaded" (issue #949). One holding only admin-only APIs, such as HA
    2026.11's "homeassistant" API, fails the same way for a voice satellite
    and for every user who is not an admin (#918). A stored id that is no
    longer registered is not counted against the selection: that is often a
    transient MCP outage, kept on purpose (#568).
    """
    selected = normalize_llm_api_value(raw)
    if not selected:
        return "llm_api_required"
    if admin_only_selection(hass, selected):
        return "llm_api_admin_only"
    return None


async def _schema_for_options(
    hass: HomeAssistant,
    opts: Mapping[str, Any],
    indexed_keys: set[str] | None = None,
    tool_api_ids: list[str] | None = None,
) -> VolDictType:
    """
    Generate the options schema for non-provider settings.

    The tool pickers list the tools of ``tool_api_ids`` when given, else of
    the selected APIs: a refused selection that loads nothing would leave them
    with no choices, so its re-render passes the stored selection instead.
    """
    # `api.name` is `entry.title` for an MCP API, which HA sets from the
    # server's own `serverInfo.name` -- remote text, in a label, in the same
    # form whose tool picker sanitizes the identical value.
    registered_apis = llm.async_get_apis(hass)
    # An admin-only API (HA 2026.11's "Home Assistant") says so in its label:
    # it loads only for a turn whose user is an admin (#918).
    hass_apis = [
        SelectOptionDict(
            label=sanitize_tool_text(api.name)
            + (" (admin users only)" if llm_api_requires_admin(api) else ""),
            value=api.id,
        )
        for api in registered_apis
    ]
    valid_api_ids = {api["value"] for api in hass_apis}
    selected_apis = normalize_llm_api_value(opts.get(CONF_LLM_HASS_API, []))
    # Stored ids that are no longer registered (e.g. a removed MCP server)
    # stay selected but are re-added as labeled selector options: without
    # them the pre-filled value fails SelectSelector validation on submit,
    # leaving the form permanently unsaveable (issue #568). Keeping them
    # selectable — rather than silently dropping them — means a transient
    # provider outage at render time can never erase the user's choice, and
    # deselecting a dead server is always an explicit user action.
    if stale := [api_id for api_id in selected_apis if api_id not in valid_api_ids]:
        LOGGER.warning(
            "LLM API ids no longer registered in Home Assistant "
            "(shown as 'no longer available' in the options form): %s",
            stale,
        )
        hass_apis.extend(
            SelectOptionDict(label=f"{api_id} (no longer available)", value=api_id)
            for api_id in stale
        )

    picker_apis = (
        selected_apis if tool_api_ids is None else normalize_llm_api_value(tool_api_ids)
    )
    live_choices, live_seen, api_names, enumerated = await _live_tool_choices(
        hass,
        picker_apis,
        indexed_keys,
    )
    selected_api_set = set(picker_apis)
    selected_exclusions = _tool_map_as_list(opts.get(CONF_TOOL_EXCLUSIONS))
    tool_exclusion_choices = _exclusion_choices(
        live_choices,
        _stale_selection_choices(
            selected_exclusions, live_seen, api_names, selected_api_set
        ),
        selected_exclusions,
    )
    selected_inclusions = _tool_map_as_list(opts.get(CONF_TOOL_INCLUSIONS))
    tool_inclusion_choices = _inclusion_choices(
        live_choices,
        _stale_selection_choices(
            selected_inclusions, live_seen, api_names, selected_api_set
        ),
        selected_inclusions,
        selected_exclusions,
        enumerated,
    )

    video_analyzer_mode_opts: list[SelectOptionDict] = [
        SelectOptionDict(label="Disable", value=VIDEO_ANALYZER_MODE_DISABLE),
        SelectOptionDict(
            label="Notify on anomaly", value=VIDEO_ANALYZER_MODE_NOTIFY_ON_ANOMALY
        ),
        SelectOptionDict(
            label="Always notify", value=VIDEO_ANALYZER_MODE_ALWAYS_NOTIFY
        ),
    ]

    context_mgmt_modes = [
        SelectOptionDict(label="Use tokens", value="true"),
        SelectOptionDict(label="Use messages", value="false"),
    ]

    schema: VolDictType = {
        vol.Optional(
            CONF_PROMPT,
            description={"suggested_value": opts.get(CONF_PROMPT)},
            default=llm.DEFAULT_INSTRUCTIONS_PROMPT,
        ): TemplateSelector(),
        vol.Optional(
            CONF_VLM_RESPONSE_LANGUAGE,
            description={
                "suggested_value": opts.get(
                    CONF_VLM_RESPONSE_LANGUAGE, RECOMMENDED_VLM_RESPONSE_LANGUAGE
                )
            },
            default=RECOMMENDED_VLM_RESPONSE_LANGUAGE,
        ): TextSelector(TextSelectorConfig(type=TextSelectorType.TEXT)),
        vol.Optional(
            CONF_VLM_PROMPT_EXTRA,
            description={
                "suggested_value": opts.get(
                    CONF_VLM_PROMPT_EXTRA, RECOMMENDED_VLM_PROMPT_EXTRA
                )
            },
            default=RECOMMENDED_VLM_PROMPT_EXTRA,
        ): TextSelector(TextSelectorConfig(type=TextSelectorType.TEXT, multiline=True)),
        vol.Optional(
            CONF_LLM_HASS_API,
            description={"suggested_value": selected_apis},
            default=[],
        ): SelectSelector(SelectSelectorConfig(options=hass_apis, multiple=True)),
        vol.Required(
            CONF_TOOL_RETRIEVAL_LIMIT,
            default=opts.get(
                CONF_TOOL_RETRIEVAL_LIMIT, RECOMMENDED_TOOL_RETRIEVAL_LIMIT
            ),
        ): NumberSelector(NumberSelectorConfig(min=1, max=20, step=1)),
        vol.Required(
            CONF_TOOL_RELEVANCE_THRESHOLD,
            default=opts.get(
                CONF_TOOL_RELEVANCE_THRESHOLD, RECOMMENDED_TOOL_RELEVANCE_THRESHOLD
            ),
        ): NumberSelector(NumberSelectorConfig(min=0.0, max=1.0, step=0.01)),
    }

    # Both tool pickers render next to the other tool-selection settings, and
    # only when there is something to list: no API selected, or every provider
    # unreachable *and* nothing stored, means the field is omitted entirely.
    # An absent field is never present in `user_input`, so a render-time
    # provider outage can never write an empty selection over a stored one.
    _add_tool_picker(
        schema, CONF_TOOL_EXCLUSIONS, tool_exclusion_choices, selected_exclusions
    )
    _add_tool_picker(
        schema, CONF_TOOL_INCLUSIONS, tool_inclusion_choices, selected_inclusions
    )

    schema.update(
        {
            vol.Optional(
                CONF_VIDEO_ANALYZER_MODE,
                description={"suggested_value": opts.get(CONF_VIDEO_ANALYZER_MODE)},
                default=RECOMMENDED_VIDEO_ANALYZER_MODE,
            ): SelectSelector(SelectSelectorConfig(options=video_analyzer_mode_opts)),
            vol.Optional(
                CONF_VIDEO_ANALYZER_UNIQUENESS_ENABLED,
                description={
                    "suggested_value": opts.get(
                        CONF_VIDEO_ANALYZER_UNIQUENESS_ENABLED,
                        RECOMMENDED_VIDEO_ANALYZER_UNIQUENESS_ENABLED,
                    )
                },
                default=opts.get(
                    CONF_VIDEO_ANALYZER_UNIQUENESS_ENABLED,
                    RECOMMENDED_VIDEO_ANALYZER_UNIQUENESS_ENABLED,
                ),
            ): BooleanSelector(),
            vol.Optional(
                CONF_VIDEO_ANALYZER_EVENT_RECORDING_ENABLED,
                description={
                    "suggested_value": opts.get(
                        CONF_VIDEO_ANALYZER_EVENT_RECORDING_ENABLED,
                        RECOMMENDED_VIDEO_ANALYZER_EVENT_RECORDING_ENABLED,
                    )
                },
                default=opts.get(
                    CONF_VIDEO_ANALYZER_EVENT_RECORDING_ENABLED,
                    RECOMMENDED_VIDEO_ANALYZER_EVENT_RECORDING_ENABLED,
                ),
            ): BooleanSelector(),
            vol.Optional(
                CONF_VIDEO_ANALYZER_RECORDING_MAX_FRAMES,
                default=opts.get(
                    CONF_VIDEO_ANALYZER_RECORDING_MAX_FRAMES,
                    RECOMMENDED_VIDEO_ANALYZER_RECORDING_MAX_FRAMES,
                ),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=1,
                    max=VIDEO_ANALYZER_RECORDING_MAX_FRAMES_MAX,
                    step=1,
                    mode=NumberSelectorMode.BOX,
                )
            ),
            vol.Optional(
                CONF_VIDEO_ANALYZER_MOTION_CAMERA_MAP,
                default=_map_as_text(
                    opts.get(CONF_VIDEO_ANALYZER_MOTION_CAMERA_MAP, {})
                ),
            ): TextSelector(
                TextSelectorConfig(type=TextSelectorType.TEXT, multiline=True)
            ),
            vol.Optional(
                CONF_FACE_API_URL,
                description={"suggested_value": opts.get(CONF_FACE_API_URL)},
            ): TextSelector(TextSelectorConfig(type=TextSelectorType.TEXT)),
            vol.Optional(
                CONF_MANAGE_CONTEXT_WITH_TOKENS,
                description={
                    "suggested_value": opts.get(CONF_MANAGE_CONTEXT_WITH_TOKENS, "true")
                },
                default=RECOMMENDED_MANAGE_CONTEXT_WITH_TOKENS,
            ): SelectSelector(
                SelectSelectorConfig(
                    options=context_mgmt_modes,
                    mode=SelectSelectorMode.DROPDOWN,
                    sort=False,
                    custom_value=False,
                )
            ),
            vol.Optional(
                CONF_MAX_TOKENS_IN_CONTEXT,
                description={"suggested_value": opts.get(CONF_MAX_TOKENS_IN_CONTEXT)},
                default=RECOMMENDED_MAX_TOKENS_IN_CONTEXT,
            ): NumberSelector(NumberSelectorConfig(min=64, max=65536, step=1)),
            vol.Optional(
                CONF_MAX_MESSAGES_IN_CONTEXT,
                description={"suggested_value": opts.get(CONF_MAX_MESSAGES_IN_CONTEXT)},
                default=RECOMMENDED_MAX_MESSAGES_IN_CONTEXT,
            ): NumberSelector(NumberSelectorConfig(min=15, max=240, step=1)),
            vol.Optional(
                CONF_CRITICAL_ACTION_PIN_ENABLED,
                description={
                    "suggested_value": opts.get(CONF_CRITICAL_ACTION_PIN_ENABLED, False)
                },
                default=opts.get(CONF_CRITICAL_ACTION_PIN_ENABLED, False),
            ): BooleanSelector(),
        }
    )

    if opts.get(CONF_CRITICAL_ACTION_PIN_ENABLED, False):
        schema[
            vol.Optional(
                CONF_CRITICAL_ACTION_PIN,
                description={
                    "suggested_value": "",
                    "placeholder": "Set/replace PIN for critical actions",
                },
            )
        ] = TextSelector(TextSelectorConfig(type=TextSelectorType.PASSWORD))

    schema[
        vol.Optional(
            CONF_SCHEMA_FIRST_YAML,
            description={"suggested_value": opts.get(CONF_SCHEMA_FIRST_YAML, False)},
            default=opts.get(CONF_SCHEMA_FIRST_YAML, False),
        )
    ] = BooleanSelector()

    video_analyzer_mode = opts.get(
        CONF_VIDEO_ANALYZER_MODE, RECOMMENDED_VIDEO_ANALYZER_MODE
    )
    if video_analyzer_mode != VIDEO_ANALYZER_MODE_DISABLE:
        schema[
            vol.Optional(
                CONF_FACE_RECOGNITION,
                description={"suggested_value": opts.get(CONF_FACE_RECOGNITION)},
                default=RECOMMENDED_FACE_RECOGNITION,
            )
        ] = BooleanSelector()

    if video_analyzer_mode != VIDEO_ANALYZER_MODE_DISABLE:
        mobile_opts = list_mobile_notify_services(hass)
        if mobile_opts:
            schema[
                vol.Optional(
                    CONF_NOTIFY_SERVICE,
                    description={"suggested_value": opts.get(CONF_NOTIFY_SERVICE)},
                    default=opts.get(CONF_NOTIFY_SERVICE, mobile_opts[0]),
                )
            ] = SelectSelector(
                SelectSelectorConfig(
                    options=[
                        SelectOptionDict(label=s.replace("notify.", ""), value=s)
                        for s in mobile_opts
                    ],
                    mode=SelectSelectorMode.DROPDOWN,
                    sort=False,
                    custom_value=False,
                )
            )
        schema[
            vol.Optional(
                CONF_VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_S,
                default=opts.get(
                    CONF_VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_S,
                    RECOMMENDED_VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_S,
                ),
            )
        ] = NumberSelector(
            NumberSelectorConfig(
                min=0,
                max=VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_MAX_S,
                step=1,
                mode=NumberSelectorMode.BOX,
                unit_of_measurement="s",
            )
        )
        schema[
            vol.Optional(
                CONF_VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_S,
                default=opts.get(
                    CONF_VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_S,
                    RECOMMENDED_VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_S,
                ),
            )
        ] = NumberSelector(
            NumberSelectorConfig(
                min=0,
                max=VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_MAX_S,
                step=1,
                mode=NumberSelectorMode.BOX,
                unit_of_measurement="s",
            )
        )

    schema.update(
        {
            vol.Optional(
                CONF_MEMORY_MAX_PER_PERSON,
                default=opts.get(
                    CONF_MEMORY_MAX_PER_PERSON, RECOMMENDED_MEMORY_MAX_PER_PERSON
                ),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=0, max=100000, step=1, mode=NumberSelectorMode.BOX
                )
            ),
            vol.Optional(
                CONF_SPEAKER_SENSORS,
                description={"suggested_value": opts.get(CONF_SPEAKER_SENSORS, [])},
                default=[],
            ): EntitySelector(EntitySelectorConfig(domain="sensor", multiple=True)),
            vol.Optional(
                CONF_VOXPRINT_WAIT, default=opts.get(CONF_VOXPRINT_WAIT, False)
            ): BooleanSelector(),
            vol.Optional(
                CONF_VOICE_TOOL_ACK,
                description={"suggested_value": opts.get(CONF_VOICE_TOOL_ACK, "")},
            ): TextSelector(TextSelectorConfig(type=TextSelectorType.TEXT)),
            vol.Optional(
                CONF_VOICE_TOOL_ACK_TIMING,
                default=opts.get(
                    CONF_VOICE_TOOL_ACK_TIMING, RECOMMENDED_VOICE_ACK_TIMING
                ),
            ): SelectSelector(
                SelectSelectorConfig(
                    options=list(VOICE_ACK_TIMINGS),
                    mode=SelectSelectorMode.DROPDOWN,
                    sort=False,
                    custom_value=False,
                    translation_key="voice_ack_timing",
                )
            ),
            vol.Optional(
                _CONF_STT_FILTERS_SECTION,
                default="speech_input_filters",
            ): ConstantSelector(
                ConstantSelectorConfig(
                    label="Speech input filters",
                    value="speech_input_filters",
                )
            ),
            vol.Optional(
                CONF_STT_HALLUCINATION_PATTERNS,
                default=_patterns_as_text(
                    opts.get(CONF_STT_HALLUCINATION_PATTERNS, [])
                ),
            ): TextSelector(
                TextSelectorConfig(type=TextSelectorType.TEXT, multiline=True)
            ),
            vol.Optional(
                CONF_STT_HALLUCINATION_EXACT_PATTERNS,
                default=_patterns_as_text(
                    opts.get(CONF_STT_HALLUCINATION_EXACT_PATTERNS, [])
                ),
            ): TextSelector(
                TextSelectorConfig(type=TextSelectorType.TEXT, multiline=True)
            ),
        }
    )

    return schema


# ---------------------------
# Config Flow
# ---------------------------


class HomeGenerativeAgentConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Home Generative Agent."""

    VERSION = CONFIG_ENTRY_VERSION
    MINOR_VERSION = CONFIG_ENTRY_MINOR_VERSION

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step."""
        if user_input is None:
            return self.async_show_form(step_id="user", data_schema=vol.Schema({}))

        return self.async_create_entry(
            title="Home Generative Agent",
            data={},
            options=dict(DEFAULT_OPTIONS),
        )

    @staticmethod
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        """Create the options flow."""
        _ = config_entry
        return HomeGenerativeAgentOptionsFlow()

    @classmethod
    @callback
    def async_get_supported_subentry_types(
        cls, config_entry: ConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return supported subentry flow handlers."""
        _ = config_entry
        return {
            SUBENTRY_TYPE_MODEL_PROVIDER: ModelProviderSubentryFlow,
            SUBENTRY_TYPE_FEATURE: FeatureSubentryFlow,
            SUBENTRY_TYPE_STT_PROVIDER: SttProviderSubentryFlow,
            SUBENTRY_TYPE_TTS_PROVIDER: TtsProviderSubentryFlow,
            SUBENTRY_TYPE_SENTINEL: SentinelSubentryFlow,
        }


# ---------------------------
# Options Flow
# ---------------------------


class HomeGenerativeAgentOptionsFlow(OptionsFlowWithReload):
    """Handle options flow for Home Generative Agent."""

    # The (hash, salt) of a PIN a refused save already accepted, or whether it
    # cleared the PIN. The PIN field re-renders blank, so the corrected save
    # arrives without it; this keeps that save from quietly leaving the old
    # PIN in force.
    _pending_pin: tuple[str, str] | None = None
    _pending_pin_cleared: bool = False

    # ---- helpers ----

    def _base_options(self) -> dict[str, Any]:
        options = dict(DEFAULT_OPTIONS)
        # Runtime lays entry.options over entry.data, so an LLM API selection
        # kept in data is the one that runs; start from it, or the form shows
        # the Assist default and saves it over that selection (issue #998).
        # Only this key: other data keys are not options.
        if CONF_LLM_HASS_API in self.config_entry.data:
            options[CONF_LLM_HASS_API] = self.config_entry.data[CONF_LLM_HASS_API]
        options.update(self.config_entry.options)
        return options

    def _indexed_tool_keys(self) -> set[str]:
        """
        Return composite keys of every tool the running entry has indexed.

        These carry the device-gated tools an options form can never enumerate
        for itself (timer intents and friends, exposed only when the requesting
        device supports them), so the picker unions them in — see the
        device-gated block in ``_live_tool_choices``.

        Best effort by design: the entry may not be loaded when the form opens,
        in which case there is no ``runtime_data`` and the picker simply falls
        back to what it can enumerate live. Failing to offer a device-gated
        tool is a smaller harm than failing to open the form.
        """
        runtime_data = getattr(self.config_entry, "runtime_data", None)
        hashes = getattr(runtime_data, "tool_content_hashes", None)
        if not isinstance(hashes, dict):
            return set()
        return {key for key in hashes if isinstance(key, str)}

    async def _maybe_edit_face_recognition_url(
        self,
        options: dict[str, Any],
        user_input: Mapping[str, Any] | None,
    ) -> str | None:
        """Validate/apply face recog URL when present; return error code or None."""
        if user_input is None or CONF_FACE_API_URL not in user_input:
            return None

        raw = _get_str(user_input, CONF_FACE_API_URL)
        if not raw:
            options.pop(CONF_FACE_API_URL, None)
            return None

        try:
            await validate_face_api_url(self.hass, raw)
        except CannotConnectError:
            return "cannot_connect"
        except Exception:
            LOGGER.exception("Unexpected exception validating face recognition api URL")
            return "unknown"

        options[CONF_FACE_API_URL] = ensure_http_url(raw)
        return None

    def _maybe_edit_pin(
        self, options: dict[str, Any], user_input: Mapping[str, Any] | None
    ) -> str | None:
        """Hash and store the critical-action PIN if provided."""
        if user_input is None:
            return None

        pin_enabled = user_input.get(
            CONF_CRITICAL_ACTION_PIN_ENABLED,
            options.get(CONF_CRITICAL_ACTION_PIN_ENABLED, False),
        )
        options[CONF_CRITICAL_ACTION_PIN_ENABLED] = pin_enabled

        if not pin_enabled:
            # Turning the PIN off removes it, so turning it back on later in
            # this form needs a new one rather than reviving the stored one.
            self._pending_pin = None
            self._pending_pin_cleared = True
            options.pop(CONF_CRITICAL_ACTION_PIN, None)
            options.pop(CONF_CRITICAL_ACTION_PIN_HASH, None)
            options.pop(CONF_CRITICAL_ACTION_PIN_SALT, None)
            return None

        if CONF_CRITICAL_ACTION_PIN not in user_input:
            if self._pending_pin is not None:
                hashed, salt = self._pending_pin
                options[CONF_CRITICAL_ACTION_PIN_HASH] = hashed
                options[CONF_CRITICAL_ACTION_PIN_SALT] = salt
            elif self._pending_pin_cleared:
                options.pop(CONF_CRITICAL_ACTION_PIN_HASH, None)
                options.pop(CONF_CRITICAL_ACTION_PIN_SALT, None)
            return None

        self._pending_pin = None
        self._pending_pin_cleared = False

        # Stored as ASCII digits, the form confirmations compare: a PIN typed
        # in full-width or Arabic-Indic digits is the same PIN.
        raw = normalize_pin(_get_str(user_input, CONF_CRITICAL_ACTION_PIN))
        options.pop(CONF_CRITICAL_ACTION_PIN, None)
        if not raw:
            options.pop(CONF_CRITICAL_ACTION_PIN_HASH, None)
            options.pop(CONF_CRITICAL_ACTION_PIN_SALT, None)
            self._pending_pin_cleared = True
            return None

        # ASCII digits once folded, the only form confirmation hashes: a
        # digit that does not fold (str.isdigit accepts some) could never be
        # confirmed.
        if (
            not (raw.isascii() and raw.isdecimal())
            or not CRITICAL_PIN_MIN_LEN <= len(raw) <= CRITICAL_PIN_MAX_LEN
        ):
            return "invalid_pin"

        hashed, salt = hash_pin(raw)
        options[CONF_CRITICAL_ACTION_PIN_HASH] = hashed
        options[CONF_CRITICAL_ACTION_PIN_SALT] = salt
        self._pending_pin = (hashed, salt)
        return None

    def _drop_empty_fields(self, final_options: dict[str, Any]) -> None:
        """Remove empty strings for fields to avoid storing empties."""
        for k in (
            CONF_FACE_API_URL,
            CONF_NOTIFY_SERVICE,
            CONF_VLM_RESPONSE_LANGUAGE,
            CONF_VLM_PROMPT_EXTRA,
            CONF_VOICE_TOOL_ACK,
        ):
            if not _get_str(final_options, k):
                final_options.pop(k, None)

    def _cleanup_ui_only_options(self, options: dict[str, Any]) -> None:
        """Remove schema-only fields before storing options."""
        options.pop(_CONF_STT_FILTERS_SECTION, None)

    def _parse_tool_picker(self, options: dict[str, Any], conf_key: str) -> None:
        """
        Convert a flat tool-picker value back to ``{api_id: [name]}``.

        Shared by the excluded-tools and always-included-tools fields, which
        store the identical shape. A dict is what storage already holds, and it
        reaches here unchanged when the picker was not rendered this pass
        (nothing enumerable) -- normalize and keep it, because the user did not
        touch it.  A list is a submitted selection: an empty one is an explicit
        "select nothing", so the key is dropped rather than stored as ``{}``,
        keeping "absent" the single spelling of the default.
        """
        raw = options.get(conf_key)
        if isinstance(raw, list):
            normalized = _list_as_tool_map(raw)
            # The picker deliberately never offered selections whose api id it
            # cannot represent, so the submitted list cannot carry them and
            # rebuilding the map from that list alone would delete them. An
            # unrelated save -- the face API URL, a token limit -- would then
            # silently discard the user's per-tool choices. Merge them back
            # from what is actually stored.
            for api_id, names in normalize_api_tool_map(
                self.config_entry.options.get(conf_key)
            ).items():
                if not api_id_is_form_representable(api_id):
                    normalized[api_id] = names
        else:
            normalized = normalize_api_tool_map(raw)
        if normalized:
            options[conf_key] = normalized
        else:
            options.pop(conf_key, None)

    def _parse_tool_exclusions(self, options: dict[str, Any]) -> None:
        """Convert the flat excluded-tools picker value to the stored map."""
        self._parse_tool_picker(options, CONF_TOOL_EXCLUSIONS)

    def _parse_tool_inclusions(self, options: dict[str, Any]) -> None:
        """Convert the flat always-included-tools picker value to the stored map."""
        self._parse_tool_picker(options, CONF_TOOL_INCLUSIONS)

    @staticmethod
    def _tool_picker_overlap_error(user_input: Mapping[str, Any]) -> str | None:
        """
        Reject a submission that both excludes and always-includes a tool.

        The runtime resolves the contradiction (the exclusion wins -- it is a
        security control and must fail closed), but storing it would mean the
        form silently accepts a selection it will never honour. Checked on the
        submitted lists only: the merge-back of unrepresentable api ids cannot
        create an overlap, because those ids are never offered in either
        picker. Exact names only: a short stored exclusion (``HassTurnOff``)
        beside an always-included ``intent__HassTurnOff`` passes, as it always
        has, and the exclusion wins at run time. The Excluded tools picker
        says so in its labels (``_exclusion_choices``) rather than the form
        refusing every save when it held the pair before.
        """
        excluded = user_input.get(CONF_TOOL_EXCLUSIONS)
        included = user_input.get(CONF_TOOL_INCLUSIONS)
        if not isinstance(excluded, list) or not isinstance(included, list):
            return None
        both = {v for v in excluded if isinstance(v, str)} & {
            v for v in included if isinstance(v, str)
        }
        if both:
            # The values embed MCP tool names — remote text, and a log-line
            # forgery sink like every other remote string this module logs.
            LOGGER.warning(
                "Options rejected: tool(s) selected as both excluded and "
                "always included: %s",
                [sanitize_tool_text(v, limit=200) for v in sorted(both)],
            )
            return "tool_excluded_and_included"
        return None

    def _parse_motion_camera_map(self, options: dict[str, Any]) -> None:
        """Convert the motion camera map text area to a dict before storing."""
        raw = options.get(CONF_VIDEO_ANALYZER_MOTION_CAMERA_MAP, "")
        if isinstance(raw, str):
            parsed = _text_as_map(raw)
            if parsed:
                options[CONF_VIDEO_ANALYZER_MOTION_CAMERA_MAP] = parsed
            else:
                options.pop(CONF_VIDEO_ANALYZER_MOTION_CAMERA_MAP, None)

    # ---- main step ----

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the options flow init step."""
        options = self._base_options()

        # First render
        if user_input is None:
            return self.async_show_form(
                step_id="init",
                data_schema=vol.Schema(
                    await _schema_for_options(
                        self.hass, options, self._indexed_tool_keys()
                    )
                ),
            )

        # Merge new input for non-validated fields
        options.update(user_input or {})
        # The frontend omits an optional text field the user emptied, so an
        # always-rendered field that is absent was cleared; update() alone
        # would keep the stored value and the feature could not be turned off.
        if CONF_VOICE_TOOL_ACK not in user_input:
            options.pop(CONF_VOICE_TOOL_ACK, None)
        if not user_input.get(CONF_SPEAKER_SENSORS):
            options.pop(CONF_SPEAKER_SENSORS, None)
        errors: dict[str, str] = {}
        api_err = _llm_api_selection_error(self.hass, options.get(CONF_LLM_HASS_API))

        # Field-specific edits with validation/normalization
        # The PIN goes first: once it passes, it is kept for the next save
        # even when a later check refuses this one (_pending_pin).
        err = self._maybe_edit_pin(options, user_input)
        if (
            not err
            and options.get(CONF_CRITICAL_ACTION_PIN_ENABLED)
            and not options.get(CONF_CRITICAL_ACTION_PIN_HASH)
        ):
            # With no PIN stored the agent lets critical actions through
            # without asking, so the switch alone would look on and do
            # nothing; ask for the PIN instead of saving that.
            err = "pin_required"
        if not err:
            err = await self._maybe_edit_face_recognition_url(options, user_input)
        if not err:
            err = self._tool_picker_overlap_error(user_input)
        if not err:
            # The agent cannot answer with no LLM API it loads ("No LLM APIs
            # could be loaded"), and storing nothing used to quietly mean
            # Assist; say so instead of saving either (issue #949).
            err = api_err
        if err:
            errors["base"] = err

        if errors:
            # Re-render with the same options and show errors. A selection
            # that loads nothing lists no tools, so the pickers keep the
            # stored selection's tools until a save changes it.
            return self.async_show_form(
                step_id="init",
                data_schema=vol.Schema(
                    await _schema_for_options(
                        self.hass,
                        options,
                        self._indexed_tool_keys(),
                        tool_api_ids=(
                            active_llm_api_ids(self._base_options())
                            if api_err
                            else None
                        ),
                    )
                ),
                errors=errors,
            )

        self._cleanup_ui_only_options(options)
        self._drop_empty_fields(options)
        self._parse_motion_camera_map(options)
        self._parse_tool_exclusions(options)
        self._parse_tool_inclusions(options)
        return self.async_create_entry(title="", data=options)
