"""Conversation support for Home Generative Agent using langgraph."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import hashlib
import importlib
import json
import logging
import re
from collections import deque
from datetime import datetime
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypedDict, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from .agent.helpers import PinReply

import homeassistant.util.dt as dt_util
import voluptuous as vol
from homeassistant.components import conversation
from homeassistant.components.conversation import (
    AssistantContentDeltaDict,
    ToolResultContentDeltaDict,
    trace,
)
from homeassistant.components.conversation.models import AbstractConversationAgent
from homeassistant.const import MATCH_ALL, STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import callback
from homeassistant.exceptions import HomeAssistantError, TemplateError, Unauthorized
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import intent, llm, template
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.event import async_track_state_change_event
from homeassistant.util import ulid
from langchain_core.globals import set_debug, set_verbose
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    HumanMessage,
    ToolCall,
    ToolMessage,
)

from .agent.automation_targets import normalize_notify_service
from .agent.graph import workflow
from .agent.helpers import (
    PIN_OUTCOME_FAILED,
    PIN_OUTCOME_PARTIAL,
    PIN_OUTCOME_UNKNOWN,
    active_llm_api_ids,
    chat_log_tool_result,
    disclose_pin_prompts,
    end_pin_turn,
    filter_excluded_tools,
    format_tool,
    is_actuation_tool,
    keep_pin_prompts,
    langchain_tool_parameters_json,
    llm_api_requires_admin,
    newest_pin_prompt,
    pending_action_expired,
    pin_length_number,
    prompts_awaiting_reply,
    refusal_line_due,
    remote_house_words,
    resolve_critical_action_policy,
    safe_convert,
    sanitize_tool_text,
    start_pin_turn,
    tool_exclusions,
    tool_index_key,
    waiting_pin_prompt,
)
from .agent.indirect_pin import (
    api_tool_name,
    build_remote_aliases,
    is_remote_home_assistant,
    remote_house_name,
)
from .agent.pin_messages import (
    describe_failed_targets,
    describe_pending_action,
    pin_msg,
)
from .agent.rag_embedding_text import (
    strip_for_embedding,
    truncate_for_embedding_index,
)
from .agent.tools import (
    MAX_PIN_ATTEMPTS,
    add_automation,
    alarm_control,
    audit_home_security,
    confirm_sensitive_action,
    forget_memory,
    get_and_analyze_camera_image,
    get_camera_history,
    get_camera_last_events,
    get_entity_history,
    list_memories,
    resolve_entity_ids,
    upsert_memory,
    write_yaml_file,
)
from .const import (
    AUTOMATION_PUSH_SERVICE_PROMPT,
    CONF_CRITICAL_ACTION_PIN_ENABLED,
    CONF_CRITICAL_ACTION_PIN_HASH,
    CONF_CRITICAL_ACTION_PIN_SALT,
    CONF_NOTIFY_SERVICE,
    CONF_PROMPT,
    CONF_SCHEMA_FIRST_YAML,
    CONF_SENTINEL_NETWORK_ENABLED,
    CONF_SPEAKER_SENSORS,
    CONF_STT_HALLUCINATION_EXACT_PATTERNS,
    CONF_STT_HALLUCINATION_PATTERNS,
    CONF_VOICE_TOOL_ACK,
    CONF_VOICE_TOOL_ACK_TIMING,
    CONF_VOXPRINT_WAIT,
    CRITICAL_ACTION_PROMPT,
    DECLINE_FOLLOW_UPS,
    DEFAULT_STT_HALLUCINATION_EXACT_PATTERNS,
    DEFAULT_STT_HALLUCINATION_PATTERNS,
    DOMAIN,
    LANGCHAIN_LOGGING_LEVEL,
    NETWORK_AUDIT_TOOL_PROMPT,
    NO_REPLY_APOLOGY,
    RECOMMENDED_SENTINEL_NETWORK_ENABLED,
    RECOMMENDED_VOICE_ACK_TIMING,
    SCHEMA_FIRST_YAML_PROMPT,
    SHARED_MEMORY_USER,
    SIGNAL_TOOL_INDEX_UPDATED,
    SPEAKER_HEARD_MAX_AGE_SECONDS,
    SPEAKER_HEARD_MAX_AHEAD_SECONDS,
    SPEAKER_KNOWN_PROMPT,
    SPEAKER_NAME_MAX_CHARS,
    SPEAKER_PERSON_PROMPT,
    SPEAKER_UNKNOWN_PROMPT,
    SUBENTRY_TYPE_MODEL_PROVIDER,
    TOOL_CALL_ERROR_SYSTEM_MESSAGE,
    TOOL_SUBSET_PROMPT,
    VOICE_ACK_TIMING_TOOL_CALL,
    VOICE_ACK_TIMING_TURN_START,
    VOICE_ACK_TIMINGS,
    VOICE_TURN_PROMPT,
)
from .core.conversation_helpers import (
    _convert_schema_json_to_yaml,
    _is_dashboard_request,
    _maybe_fix_dashboard_entities,
)
from .core.fallback import (
    EMBEDDING_TIMEOUT_HOLD_S,
    EmbeddingsCircuitOpenError,
    EmbeddingsUnavailableError,
    skipping_unreachable_providers,
)
from .core.memories import memory_user as memory_store_user
from .core.openai_client import SEPARATED_REASONING_KWARG, THINKING_OFF_LS_PARAM
from .core.pipeline_guard import async_check_pin_pipeline_conflict
from .core.subentry_resolver import held_local_features
from .core.utils import (
    builds_differ,
    close_pending_coroutines,
    extract_final,
    gather_store_puts_in_chunks,
    local_chat_session,
    verify_pin,
)

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterable,
        AsyncIterator,
        Callable,
        Iterable,
        Mapping,
    )

    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import Event, EventStateChangedData, HomeAssistant
    from homeassistant.core import State as HAState
    from homeassistant.helpers.entity_platform import AddEntitiesCallback
    from homeassistant.util.json import JsonObjectType
    from langchain_core.runnables import RunnableConfig

    from .agent.graph import State
    from .core.runtime import HGAConfigEntry, HGAData

_LOGGER = logging.getLogger(__name__)

# Cap on the error detail appended to the user-visible fallback chat message.
_STREAM_ERROR_REASON_MAX_CHARS = 280

# How long a turn waits for the tool-index top-up it started, so the tools it
# brought can be found on that same turn. Past it the turn goes on with the
# tools already indexed, and the write finishes in the background (#1289).
_TOOL_INDEX_DELTA_WAIT_S = 10.0
# A top-up writes one tool first, then this many at once for as long as a write
# takes no longer than the limit. The store runs its operations one batch after
# another, so a turn's tool search waits for the batch in progress: on slow
# hardware that must be one tool.
_TOOL_INDEX_DELTA_BATCH = 4
_TOOL_INDEX_DELTA_FAST_S = 1.0

# Page size for listing the tool index. `BaseStore.asearch` defaults to 10, so
# the eviction sweep has to page explicitly or it would see a tenth of the
# index and "evict" nothing.
_TOOL_INDEX_PAGE_SIZE = 100


# What HA's ChatLog.continue_conversation reads as "keep listening": the reply
# ends with a question mark (Latin, Greek or fullwidth).
_CONTINUE_MARKS = ("?", ";", "\uff1f")


def _recommit_final_assistant_content(chat_log: conversation.ChatLog) -> None:
    """
    Re-fire CONTENT_ADDED for the final AssistantContent.

    The HA frontend's streaming UI only shows the final content in the main
    chat area when CONTENT_ADDED fires. async_add_delta_content_stream flushes
    via async_add_assistant_content, which does NOT fire CONTENT_ADDED for
    AssistantContent; re-committing via
    async_add_assistant_content_without_tools does fire it. Runs even on
    cancellation so the UI is consistent if HA reads partial chat_log state
    after a cancelled turn.
    """
    if (
        chat_log.content
        and isinstance(chat_log.content[-1], conversation.AssistantContent)
        and not chat_log.content[-1].tool_calls
        and chat_log.content[-1].content
    ):
        _final_content = cast("conversation.AssistantContent", chat_log.content.pop())
        chat_log.async_add_assistant_content_without_tools(_final_content)


def _no_chat_model_message(entry: ConfigEntry, *, has_provider: bool) -> str:
    """
    Say why the Conversation model cannot answer, and what to change.

    *has_provider* is whether a provider serves the Conversation feature; one
    can exist and not serve it (#1216).
    """
    if not any(
        subentry.subentry_type == SUBENTRY_TYPE_MODEL_PROVIDER
        for subentry in entry.subentries.values()
    ):
        return (
            "This integration isn't configured with a model provider. "
            "Go to Settings -> Devices & Services -> Home Generative Agent -> "
            "Add Model Provider."
        )
    if has_provider:
        return (
            "This model doesn't support tool calling. "
            "Choose a compatible model or provider."
        )
    msg = (
        "The Conversation feature is stopped because it has no model provider "
        "it can use. Choose one for it in the Home Generative Agent settings."
    )
    if "chat" in held_local_features(entry):
        msg += " Home Assistant's Repairs page has the details."
    return msg


def _streaming_failure_content(stream_error: Exception | None) -> str:
    """
    Build the user-visible chat message for a failed streaming turn.

    Includes the real failure reason so it is debuggable from the chat log
    instead of only from home-assistant.log (issue #502). Only
    HomeAssistantError messages are surfaced verbatim — they are authored by
    this integration (e.g. "Model invocation failed: ...") and safe to show.
    Arbitrary exceptions may carry internals (DSNs, paths, request IDs), and
    this text is rendered in chat, spoken by voice pipelines, and persisted
    into the model's future context, so they surface only their class name.
    """
    if stream_error is None:
        return "I'm sorry, I was unable to respond in time. Please try again."
    if not isinstance(stream_error, HomeAssistantError):
        return (
            f"I'm sorry, I was unable to respond "
            f"({type(stream_error).__name__}). Please try again."
        )
    reason = str(stream_error) or type(stream_error).__name__
    if len(reason) > _STREAM_ERROR_REASON_MAX_CHARS:
        reason = reason[:_STREAM_ERROR_REASON_MAX_CHARS] + "…"
    return f"I'm sorry, I was unable to respond: {reason}"


if LANGCHAIN_LOGGING_LEVEL == "verbose":
    set_verbose(True)
    set_debug(False)
elif LANGCHAIN_LOGGING_LEVEL == "debug":
    set_verbose(False)
    set_debug(True)
else:
    set_verbose(False)
    set_debug(False)


# Appended to the user message of a turn Home Assistant's own agent answered
# with a tool (a local intent), so the model reads it as done. Model-facing.
HANDLED_ELSEWHERE_NOTE = (
    "(Home Assistant already handled this request directly: {answer})"
)
HANDLED_ELSEWHERE_NOTE_NO_ANSWER = (
    "(Home Assistant already handled this request directly.)"
)


def _convert_content(
    content: conversation.UserContent | conversation.AssistantContent,
    message_id: str,
) -> HumanMessage | AIMessage:
    """
    Convert HA native chat messages to LangChain messages.

    Only called with UserContent or tool-call-free AssistantContent (filtered
    upstream — see _async_get_message_history). The id is derived from the
    entry's position in chat_log so that ingesting the same entry twice
    upserts the message in the thread instead of appending a second copy.
    """
    if isinstance(content, conversation.UserContent):
        return HumanMessage(content=content.content or "", id=message_id)
    return AIMessage(content=content.content or "", id=message_id)


def _spoken_answer(turn: list[tuple[int, Any]]) -> str:
    """Return the text a turn ended with, or "" when it ended without one."""
    for _, entry in reversed(turn[1:]):
        if (
            isinstance(entry, conversation.AssistantContent)
            and not entry.tool_calls
            and entry.content
        ):
            return entry.content.strip()
    return ""


def _handled_elsewhere(question: str, answer: str) -> str:
    """Mark a request another agent already answered with a tool (#588, #671)."""
    if answer:
        return f"{question} {HANDLED_ELSEWHERE_NOTE.format(answer=answer)}"
    return f"{question} {HANDLED_ELSEWHERE_NOTE_NO_ANSWER}"


def _normalize_ai_content(content: str | list) -> str | None:
    """
    Normalize AIMessage.content to str for HA AssistantContent.

    AIMessage.content is str for most providers, or list[dict] (content blocks) for
    providers that return structured output (e.g. Anthropic). Extracts text blocks
    only; returns None if the result is empty.

    Handles both 'text' (final AIMessage) and 'text_delta' (Anthropic streaming
    chunks) block types so the function works for both streaming and non-streaming
    invocation paths.
    """
    if isinstance(content, str):
        return content or None
    parts = [
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") in ("text", "text_delta")
    ]
    return "\n".join(parts) or None


def _normalize_tool_result(content: Any) -> JsonObjectType:
    """
    Normalize ToolMessage.content to JsonObjectType for HA ToolResultContent.

    ToolMessage.content is str for plain string results (HA tools serialize their
    response via json.dumps, so the content is a JSON-encoded string), or list[dict]
    (content blocks) from some providers (e.g. Anthropic).

    HA intent tools (e.g. HassTurnOn) return a JSON string whose decoded form
    contains a ``response_type`` key (e.g. ``"action_done"``).  If the raw dict
    is stored in ToolResultContent the HA frontend mistakes it for the final
    conversation response and renders an empty speech bubble.  We detect that
    shape and re-encode it so only the meaningful payload is kept.
    """
    if isinstance(content, str):
        # HA tools produce json.dumps(response) as content, so try to deserialize
        # back to a dict to avoid double-escaping in Show Details.
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                return _sanitize_tool_result_dict(parsed)
        except (json.JSONDecodeError, ValueError):
            pass
        return {"result": content}
    if isinstance(content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ]
        return {"result": "\n".join(parts)}
    return {"result": str(content)}


def _sanitize_tool_result_dict(d: dict[str, Any]) -> JsonObjectType:
    """
    Reformat HA intent-response dicts to avoid frontend misinterpretation.

    HA intent tools (e.g. HassTurnOn) return a dict with ``response_type`` and
    ``speech`` keys that mirror the top-level ConversationResult shape.  When
    stored verbatim in ToolResultContent the HA frontend mistakes it for the
    final conversation response and renders an empty speech bubble.  We flatten
    the meaningful payload instead.
    """
    if "response_type" not in d:
        return d

    out: dict[str, Any] = {"result": d["response_type"]}

    # Lift the plain-speech text when present (non-empty string).
    speech = d.get("speech")
    if isinstance(speech, dict):
        plain = speech.get("plain")
        if isinstance(plain, dict):
            text = plain.get("speech")
            if text:
                out["result"] = text

    # Preserve the data payload (success/failed entity lists, etc.).
    data = d.get("data")
    if isinstance(data, dict):
        out.update(data)

    return out


def _populate_chat_log_from_response(
    chat_log: conversation.ChatLog,
    agent_id: str,
    new_messages: list[AnyMessage],
) -> None:
    """
    Backfill chat_log with LangGraph response messages for HA Show Details.

    Walks new_messages (the messages produced this turn: everything after the
    current request in the returned thread) and appends AssistantContent and
    ToolResultContent entries so HA's "Show Details" panel renders the full tool
    call / result chain.

    All ToolInput entries use external=True because LangGraph, not HA, executed the
    tools. async_add_assistant_content_without_tools() raises ValueError if any
    ToolInput has external=False.

    chat_log state is not persisted across HA restarts. The LangGraph PostgreSQL
    checkpointer holds the full conversation history; chat_log is repopulated each
    turn from the ainvoke() response slice.
    """
    for msg in new_messages:
        if isinstance(msg, AIMessage):
            if msg.tool_calls:
                tool_inputs = [
                    llm.ToolInput(
                        tool_name=tc["name"],
                        tool_args=tc["args"],
                        id=tc["id"] or ulid.ulid_now(),
                        external=True,
                    )
                    for tc in msg.tool_calls
                ]
                chat_log.async_add_assistant_content_without_tools(
                    conversation.AssistantContent(
                        agent_id=agent_id,
                        content=_normalize_ai_content(msg.content),
                        tool_calls=tool_inputs,
                    )
                )
            else:
                chat_log.async_add_assistant_content_without_tools(
                    conversation.AssistantContent(
                        agent_id=agent_id,
                        content=_normalize_ai_content(msg.content),
                    )
                )
        elif isinstance(msg, ToolMessage):
            chat_log.async_add_assistant_content_without_tools(
                conversation.ToolResultContent(
                    agent_id=agent_id,
                    tool_call_id=msg.tool_call_id,
                    tool_name=msg.name or "",
                    **chat_log_tool_result(
                        _normalize_tool_result(msg.content),
                        error=msg.status == "error",
                    ),
                )
            )


def _handle_on_chat_model_end(
    data: dict[str, Any],
    pending_tool_map: dict[str, ToolCall],
    unidentified_call_ids: deque[str],
) -> AssistantContentDeltaDict | None:
    """
    Process on_chat_model_end events to record tool calls.

    Updates pending_tool_map with new tool calls and handles ULID generation
    for calls without native IDs, tracking them in unidentified_call_ids for
    later correlation.
    """
    msg = data.get("output")
    if not isinstance(msg, AIMessage) or not msg.tool_calls:
        return None

    call_id_map = []
    for tc in msg.tool_calls:
        orig_id = tc.get("id")
        call_id = orig_id or ulid.ulid_now()
        if not orig_id:
            unidentified_call_ids.append(call_id)
        pending_tool_map[call_id] = tc
        call_id_map.append(call_id)

    return AssistantContentDeltaDict(
        tool_calls=[
            llm.ToolInput(
                tool_name=str(tc["name"]),
                tool_args=cast("dict[str, Any]", tc["args"]),
                id=call_id_map[i],
                external=True,
            )
            for i, tc in enumerate(msg.tool_calls)
        ]
    )


def _handle_on_chain_end(
    data: dict[str, Any],
    pending_tool_map: dict[str, ToolCall],
    unidentified_call_ids: deque[str],
) -> list[ToolResultContentDeltaDict]:
    """
    Process on_chain_end events for the action node to yield tool results.

    Correlates results back to pending tool calls (handling ID-less correlation
    via unidentified_call_ids) and yields ToolResultContentDeltaDicts. Any
    tools that did not return a result are yielded as synthetic rejections.
    """
    output = data.get("output")
    # LangGraph emits two on_chain_end events for "action":
    # (a) node function event: output = {"messages": [ToolMessage, ...]}
    # (b) graph-level state event: output = full updated messages list
    # We only want (a). Skip anything that is not a dict (e.g. the list in (b)).
    if not isinstance(output, dict):
        return []

    messages = cast("list[Any]", output.get("messages", []))
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]

    deltas: list[ToolResultContentDeltaDict] = []

    # 1. Yield successful results and remove from pending map.
    for msg in tool_messages:
        tool_call_id = msg.tool_call_id
        # Fallback correlation for models without tool IDs.
        if (
            (not tool_call_id or tool_call_id == "None")
            and unidentified_call_ids
            and unidentified_call_ids[0] in pending_tool_map
        ):
            tool_call_id = unidentified_call_ids.popleft()

        if tool_call_id in pending_tool_map:
            pending_tool_map.pop(tool_call_id)
            deltas.append(
                cast(
                    "ToolResultContentDeltaDict",
                    {
                        "role": "tool_result",
                        "tool_call_id": str(tool_call_id),
                        "tool_name": str(msg.name or ""),
                        **chat_log_tool_result(
                            _normalize_tool_result(msg.content),
                            error=msg.status == "error",
                        ),
                    },
                )
            )

    # 2. Yield synthetic rejections for any calls that didn't return a result.
    deltas.extend(
        _get_synthetic_rejections(
            pending_tool_map, "Tool execution rejected by routing policy."
        )
    )
    pending_tool_map.clear()
    unidentified_call_ids.clear()
    return deltas


def _get_synthetic_rejections(
    pending_tool_map: dict[str, ToolCall], error_msg: str
) -> list[ToolResultContentDeltaDict]:
    """
    Generate synthetic tool result rejections for pending calls.

    Used when a tool execution is rejected by policy or fails mid-stream,
    ensuring Home Assistant receives a final state for all initiated calls.
    """
    return [
        cast(
            "ToolResultContentDeltaDict",
            {
                "role": "tool_result",
                "tool_call_id": call_id,
                "tool_name": tc.get("name") or "tool",
                **chat_log_tool_result({"error": error_msg}, error=True),
            },
        )
        for call_id, tc in pending_tool_map.items()
    ]


def _handle_on_chat_model_stream(
    data: dict[str, Any],
) -> AssistantContentDeltaDict | None:
    """
    Process on_chat_model_stream events to yield text tokens.

    Yields text content even if the chunk also contains tool call chunks,
    ensuring that mid-message tool calls do not swallow preceding text.
    """
    chunk = data.get("chunk")
    if not isinstance(chunk, AIMessageChunk):
        return None

    if chunk_text := _normalize_ai_content(chunk.content):
        return AssistantContentDeltaDict(content=chunk_text)
    return None


def _process_stream_event(
    event: Mapping[str, Any],
    pending_tool_map: dict[str, ToolCall],
    unidentified_call_ids: deque[str],
) -> Iterator[AssistantContentDeltaDict | ToolResultContentDeltaDict]:
    """
    Process a single LangGraph event and yield HA ChatLog deltas.

    Dispatches LangGraph astream_events (start, stream, end) to the appropriate
    handler based on the node and event type. Manages the orchestration of
    token streaming and tool call/result lifecycle.
    """
    metadata = cast("dict[str, Any]", event.get("metadata", {}))
    node = metadata.get("langgraph_node") or event.get("name")
    event_type = event.get("event")
    data = cast("dict[str, Any]", event.get("data", {}))

    if node == "agent":
        if event_type == "on_chat_model_start":
            yield AssistantContentDeltaDict(role="assistant")
        elif (
            event_type == "on_chat_model_stream"
            and (delta := _handle_on_chat_model_stream(data))
        ) or (
            event_type == "on_chat_model_end"
            and (
                delta := _handle_on_chat_model_end(
                    data, pending_tool_map, unidentified_call_ids
                )
            )
        ):
            yield delta
    elif node in ("action", "tool_loop_guard") and event_type == "on_chain_end":
        # The guard answers the calls it cuts off with "not run" results.
        yield from _handle_on_chain_end(data, pending_tool_map, unidentified_call_ids)


def _nonstreaming_text(event: Mapping[str, Any]) -> str | None:
    """
    Return text from on_chat_model_end for providers that don't stream.

    Returns None when the message has tool calls or no usable text content.
    """
    data = cast("dict[str, Any]", event.get("data", {}))
    end_msg = data.get("output")
    if (
        isinstance(end_msg, AIMessage)
        and not end_msg.tool_calls
        and (text := _normalize_ai_content(end_msg.content))
    ):
        return text
    return None


class VoiceAck(NamedTuple):
    """The configured acknowledgement for this turn and when to speak it."""

    text: str = ""
    timing: str = RECOMMENDED_VOICE_ACK_TIMING


def _voice_tool_acknowledgement(
    options: Mapping[str, Any], user_input: conversation.ConversationInput
) -> VoiceAck:
    """
    Return this turn's acknowledgement and its timing; empty text means none.

    Only an Assist satellite turn counts: a device id alone is also sent with
    typed pipeline runs (for area context), so it does not mean anyone is
    listening. Commands matched by local intents never reach this agent.

    A missing sentence mark is added, because a streaming TTS engine holds
    text back until it sees a sentence end, and without one the phrase would
    wait for the answer instead of filling the tool run.
    """
    if not user_input.satellite_id:
        return VoiceAck()
    text = str(options.get(CONF_VOICE_TOOL_ACK) or "").strip()
    if text and not text.rstrip(_ACK_CLOSERS).endswith(_ACK_SENTENCE_ENDINGS):
        text += "."
    timing = options.get(CONF_VOICE_TOOL_ACK_TIMING)
    if timing not in VOICE_ACK_TIMINGS:
        timing = RECOMMENDED_VOICE_ACK_TIMING
    return VoiceAck(text, str(timing))


def _voice_turn_prompt(user_input: conversation.ConversationInput) -> str:
    """
    Return the instruction for a spoken turn; empty for a typed one.

    Only a satellite turn counts, as for the acknowledgement: there a reply
    ending in a question reopens the microphone (#954). It changes between
    turns of one conversation, so it goes in the volatile part of the prompt.
    """
    return VOICE_TURN_PROMPT if user_input.satellite_id else ""


def _decline_entry(language: str | None) -> tuple[str, str, str] | None:
    """Return the turn's language's entry of DECLINE_FOLLOW_UPS, if it has one."""
    return DECLINE_FOLLOW_UPS.get((language or "").split("-")[0].lower())


def _decline_reply(text: str, language: str | None) -> str | None:
    """
    Return the fixed line for a reply that only declines; None for any other.

    The pattern is the turn's language's, and the whole reply has to match,
    so "No, the kitchen one" is left for the model (#954).
    """
    entry = _decline_entry(language)
    if entry is None:
        return None
    return (
        entry[2]
        if re.fullmatch(rf"\W*(?:{entry[0]})\W*", text, flags=re.IGNORECASE)
        else None
    )


def _asks_if_there_is_more(text: object, language: str | None) -> bool:
    """
    Return True for a reply that ends by asking only whether there is more.

    "Is there anything else I can help with?" is closed by a "No"; any other
    question may need the "No" for something, and is the model's (#954).
    """
    entry = _decline_entry(language)
    if entry is None or not isinstance(text, str):
        return False
    text = text.rstrip()
    if not text.endswith(_CONTINUE_MARKS):
        return False
    last_sentence = re.split(r"[.!?;\uff1f\n]", text[:-1])[-1]
    return bool(re.search(entry[1], last_sentence, flags=re.IGNORECASE))


def _message_text(message: object) -> str | None:
    """Return the text of a reply of the agent's that calls no tool."""
    if not isinstance(message, AIMessage) or message.tool_calls:
        return None
    content = message.content
    if isinstance(content, str):
        return content
    return " ".join(
        str(part.get("text", ""))
        for part in content
        if isinstance(part, dict) and part.get("type") == "text"
    )


def _reply_before_this_turn(
    chat_log: conversation.ChatLog, agent_id: str
) -> str | None:
    """
    Return what the conversation last heard, when this agent said it.

    The chat log holds what was spoken, fixed lines included, by every agent
    on the pipeline; its last entry is this turn's request.
    """
    for entry in reversed(chat_log.content):
        if getattr(entry, "role", None) == "user":
            continue
        if (
            getattr(entry, "role", None) == "assistant"
            and getattr(entry, "agent_id", None) == agent_id
        ):
            return getattr(entry, "content", None)
        return None
    return None


def _get_stt_hallucination_patterns(
    options: dict[str, Any],
) -> tuple[str, ...]:
    """Parse STT substring-match patterns from options (list or legacy string)."""
    raw = options.get(
        CONF_STT_HALLUCINATION_PATTERNS, DEFAULT_STT_HALLUCINATION_PATTERNS
    )
    if isinstance(raw, list):
        return tuple(p.strip().lower() for p in raw if isinstance(p, str) and p.strip())
    if isinstance(raw, str):
        if not raw:
            return ()
        # Normalise newlines to commas so users can type one pattern per line
        raw = raw.replace("\n", ",")
        return tuple(p.strip().lower() for p in raw.split(",") if p.strip())
    return ()


def _get_stt_hallucination_exact_patterns(
    options: dict[str, Any],
) -> tuple[str, ...]:
    """Parse STT exact-match patterns from options (list or legacy string)."""
    raw = options.get(
        CONF_STT_HALLUCINATION_EXACT_PATTERNS,
        DEFAULT_STT_HALLUCINATION_EXACT_PATTERNS,
    )
    if isinstance(raw, list):
        return tuple(p.strip().lower() for p in raw if isinstance(p, str) and p.strip())
    if isinstance(raw, str):
        if not raw:
            return ()
        raw = raw.replace("\n", ",")
        return tuple(p.strip().lower() for p in raw.split(",") if p.strip())
    return ()


def _is_stt_hallucination(
    text: str | None,
    substring_patterns: tuple[str, ...],
    exact_patterns: tuple[str, ...],
) -> bool:
    """
    Determine whether the text is a phantom STT transcription of noise.

    Matches case-insensitive:
      - substring_patterns: partial match ('sub' matches 'Subtitles')
      - exact_patterns: full text must equal pattern (after lower-casing)
    """
    if not text:
        return False
    lowered = text.lower()
    return any(pat in lowered for pat in substring_patterns) or any(
        lowered == pat for pat in exact_patterns
    )


# Mirrors tts._SENTENCE_ENDINGS / _SENTENCE_CLOSERS: marks that end a
# sentence, and quotes or brackets that may follow one.
_ACK_SENTENCE_ENDINGS = (
    ".",
    "!",
    "?",
    "\u2026",
    "\u3002",
    "\uff01",
    "\uff1f",
    "\u061f",
    "\u0964",
    "\u0965",
)
_ACK_CLOSERS = "\"')]}\u00bb\u201d\u2019\u300d\u300f"
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
# Searched in the original text: indexing str.lower() would misplace every cut
# after a character whose lowercase is longer (Turkish "İ" becomes two).
_THINK_OPEN_RE = re.compile(re.escape(_THINK_OPEN), re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(re.escape(_THINK_CLOSE), re.IGNORECASE)
# Qwen3-family models, which can write a short draft, then a stray </think>,
# then the answer, even with thinking off (#1017: qwen3.8 on Ollama, 1 turn in
# 5). Each of their turns is held this many characters, so a draft that ends in
# the tag is dropped before a voice satellite reads it (#1019). Qwen3's
# instruct and coder variants do not think.
_STRAY_CLOSE_MODEL_RE = re.compile(r"qwen3|qwq|deepseek-r1", re.IGNORECASE)
_NON_REASONING_VARIANT_RE = re.compile(r"instruct|coder", re.IGNORECASE)
_SHORT_HOLD_CHARS = 300
# Models whose template opens <think> in the prompt: QwQ, DeepSeek-R1 and the
# Qwen3 "Thinking" models. An OpenAI-compatible server with no reasoning
# parser streams all their reasoning, then a bare </think>, so a turn of
# theirs is held until that tag, or until the turn ends (#1019).
_PROMPT_OPENED_MODEL_RE = re.compile(r"qwq|deepseek-r1|thinking", re.IGNORECASE)
_HOLD_SHORT = "short"
_HOLD_FULL = "full"


def _think_hold(metadata: Mapping[str, Any]) -> str | None:
    """
    Return how a model turn's text is held for a bare ``</think>``, or None.

    Read from the model call's LangSmith metadata. The full hold is only for
    a model off Ollama (HGA sets Ollama's thinking and Ollama keeps reasoning
    out of the reply) whose thinking HGA did not turn off; a server that
    sends reasoning in a field of its own lifts it at its first chunk
    (CompatibleChatOpenAI).
    """
    model = metadata.get("ls_model_name")
    if not isinstance(model, str) or _NON_REASONING_VARIANT_RE.search(model):
        return None
    if (
        metadata.get("ls_provider") != "ollama"
        and not metadata.get(THINKING_OFF_LS_PARAM)
        and _PROMPT_OPENED_MODEL_RE.search(model)
    ):
        return _HOLD_FULL
    if _STRAY_CLOSE_MODEL_RE.search(model):
        return _HOLD_SHORT
    return None


def _reasoning_sent_apart(event: Mapping[str, Any]) -> bool:
    """Return whether a stream event's chunk came with separated reasoning."""
    if event.get("event") != "on_chat_model_stream":
        return False
    chunk = (event.get("data") or {}).get("chunk")
    return bool(getattr(chunk, "additional_kwargs", {}).get(SEPARATED_REASONING_KWARG))


def _partial_tag_len(text: str, tag: str) -> int:
    """Return how many trailing chars of ``text`` could start ``tag``."""
    for size in range(min(len(tag) - 1, len(text)), 0, -1):
        if text[-size:].lower() == tag[:size]:
            return size
    return 0


class _ThinkStreamFilter:
    """
    Drop ``<think>`` blocks from streamed text, as extract_final does whole.

    A voice pipeline speaks the deltas as they arrive, before the cleaned
    final text replaces the streamed copy, so reasoning a model writes inline
    (qwen3 or deepseek-r1 behind a server without a reasoning parser) has to
    be removed here or it is read aloud. Tags can straddle deltas, so a
    possible tag prefix at the end of a delta is held until the next one.
    An unclosed block runs to the end of the model turn, like extract_final.

    A bare ``</think>`` before any ``<think>`` (the opening tag was in the
    prompt, as with Qwen3 templates) drops whatever text is still held before
    it. Text already sent cannot be taken back: a voice satellite may have
    spoken it. So some models' turns are held (see _think_hold, #1019): a
    Qwen3-family turn for its first _SHORT_HOLD_CHARS, long enough for a
    stray draft and its tag; a prompt-opened reasoner's turn until the tag,
    or until the turn ends when it wrote none. A turn that ends early (an
    error, or a fallback taking over) releases a short hold's text, most
    likely the answer, and drops a full hold's, most likely reasoning.

    Whitespace follows extract_final(collapse_whitespace=False): once a block
    has been removed, the reply's outer whitespace is stripped and nothing
    inside it is touched. Leading whitespace is dropped until the first
    visible text; trailing whitespace is held until more text follows it and
    dropped at the end of the turn.
    """

    def __init__(self) -> None:
        self._reset()

    def _reset(self, hold: str | None = None) -> None:
        """Start a new model turn, its text held as ``hold`` says."""
        self._hold = hold
        self._pending = ""
        self._inside = False
        self._removed = False
        self._emitted = False
        self._held_space = ""
        # A bare </think> ends prompt-opened reasoning only before any <think>
        # and only once, as in extract_final.
        self._bare_close_possible = True

    def _visible(self, text: str) -> str:
        """Apply the outer-whitespace rule to text outside any block."""
        text = self._held_space + text
        self._held_space = ""
        if self._removed:
            if not self._emitted:
                text = text.lstrip()
            body = text.rstrip()
            self._held_space = text[len(body) :]
            text = body
        if text:
            self._emitted = True
        return text

    def feed(self, text: str) -> str:
        """Return the part of ``text`` that is safe to show and speak."""
        self._pending += text
        out: list[str] = []
        while self._pending:
            if self._inside:
                close = _THINK_CLOSE_RE.search(self._pending)
                if close is None:
                    keep = _partial_tag_len(self._pending, _THINK_CLOSE)
                    self._pending = self._pending[len(self._pending) - keep :]
                    break
                self._pending = self._pending[close.end() :]
                self._inside = False
                continue
            opening = _THINK_OPEN_RE.search(self._pending)
            closing = (
                _THINK_CLOSE_RE.search(self._pending)
                if self._bare_close_possible
                else None
            )
            if closing is not None and (
                opening is None or closing.start() < opening.start()
            ):
                # A bare </think> ends reasoning whose <think> was in the
                # prompt (Qwen3 templates, #1017): drop what is still held.
                self._pending = self._pending[closing.end() :]
                self._removed = True
                self._bare_close_possible = False
                continue
            if opening is not None:
                out.append(self._visible(self._pending[: opening.start()]))
                self._pending = self._pending[opening.end() :]
                self._inside = True
                self._removed = True
                self._bare_close_possible = False
                continue
            keep = _partial_tag_len(self._pending, _THINK_OPEN)
            if self._bare_close_possible:
                keep = max(keep, _partial_tag_len(self._pending, _THINK_CLOSE))
                if self._hold == _HOLD_FULL or (
                    self._hold == _HOLD_SHORT
                    and len(self._pending) <= _SHORT_HOLD_CHARS
                ):
                    # Possibly reasoning: kept until its </think> drops it.
                    keep = len(self._pending)
                else:
                    # Past the short hold: the text streams from here.
                    self._hold = None
            out.append(self._visible(self._pending[: len(self._pending) - keep]))
            self._pending = self._pending[len(self._pending) - keep :]
            break
        return "".join(out)

    def filter(
        self,
        event_type: Any,
        deltas: Iterable[AssistantContentDeltaDict | ToolResultContentDeltaDict],
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[AssistantContentDeltaDict | ToolResultContentDeltaDict]:
        """
        Yield one event's ``deltas`` with content filtered; drop emptied ones.

        Model-call boundaries end a turn: a start discards anything a failed
        turn left held and, from the event's ``metadata``, says whether the
        model's text is held until its reasoning ends; an end releases text
        held as a possible tag ahead of the turn's tool calls.
        """
        if event_type == "on_chat_model_start":
            if tail := self.abandon():
                yield AssistantContentDeltaDict(content=tail)
            self._reset(_think_hold(metadata or {}))
        elif event_type == "on_chat_model_end" and (tail := self.flush()):
            yield AssistantContentDeltaDict(content=tail)
        for delta in deltas:
            if content := delta.get("content"):
                text = self.feed(content)
                if not text:
                    continue
                yield cast(
                    "AssistantContentDeltaDict | ToolResultContentDeltaDict",
                    {**delta, "content": text},
                )
            else:
                yield delta

    def reasoning_separated(self) -> str:
        """
        End a full hold: the server sends reasoning apart, so no tag is coming.

        Returns the text held so far, now safe to show.
        """
        if self._hold != _HOLD_FULL:
            return ""
        self._hold = None
        return self.feed("")

    def abandon(self) -> str:
        """
        End a turn that stopped before its end: return what may still be shown.

        A short hold's text is most likely the answer and goes out, as it would
        have streamed without the hold; a full hold's, most likely reasoning,
        is dropped, like the partial tag any turn may leave held.
        """
        hold = self._hold
        tail = self.flush()
        return tail if hold == _HOLD_SHORT else ""

    def flush(self) -> str:
        """End the model turn: return held text that never became a tag."""
        tail = "" if self._inside else self._visible(self._pending)
        self._reset()
        return tail


# HA's Assist pipeline starts streaming speech only after more than this many
# characters, or on text followed by a tool call. Read from HA at runtime; this
# is the value when it cannot be read.
_DEFAULT_STREAM_RESPONSE_CHARS = 60

# Where HA keeps STREAM_RESPONSE_CHARS, newest first: 2026.10 moved it from
# assist_pipeline/pipeline.py to assist_pipeline/default_pipeline.py.
_STREAM_RESPONSE_CHARS_MODULES = (
    "homeassistant.components.assist_pipeline.default_pipeline",
    "homeassistant.components.assist_pipeline.pipeline",
)


@functools.cache
def _stream_response_chars() -> int:
    """Return the Assist pipeline's streaming threshold, or the known default."""
    # Imported lazily and defensively: assist_pipeline is an after_dependency
    # and the constant is internal. If it moves, the default keeps the same
    # behavior, and if HA's rule changes, padding only fails to start early.
    for module_name in _STREAM_RESPONSE_CHARS_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        value = getattr(module, "STREAM_RESPONSE_CHARS", None)
        if isinstance(value, int):
            return value
    return _DEFAULT_STREAM_RESPONSE_CHARS


def _padded_for_streaming(text: str) -> str:
    """
    Pad ``text`` until HA's pipeline starts streaming it, and end its sentence.

    The pipeline begins speaking only past its character threshold or on
    text followed by a tool call. A short phrase at the start of a turn meets
    neither, so it would be held until the model's own reply pushed the count
    over -- after the prefill it was meant to cover (#671). The pipeline
    counts every character it receives. The blank line matters too: engines
    that split with sentence-stream (HGA's, ElevenLabs, Wyoming) hold a
    finished sentence until the next word, and a blank line releases it at
    once. Speech engines drop the whitespace.
    """
    text += "\n\n"
    return text + " " * max(0, _stream_response_chars() + 1 - len(text))


def _reply_entry(content: list[Any], ack_index: int | None) -> Any | None:
    """
    Return the turn's last chat_log entry, unless it is only the acknowledgement.

    Recovery and the no-reply guard both judge a turn by its last entry. A
    turn-start acknowledgement is an AssistantContent written before the model
    runs, so a turn that then failed, or produced only reasoning, would look
    answered and the user would hear "One moment." and nothing else.
    """
    if not content:
        return None
    if ack_index is not None and len(content) == ack_index + 1:
        return None
    return content[-1]


async def _with_tool_acknowledgement(
    deltas: AsyncGenerator[AssistantContentDeltaDict | ToolResultContentDeltaDict],
    acknowledgement: str,
) -> AsyncIterator[AssistantContentDeltaDict | ToolResultContentDeltaDict]:
    """
    Insert ``acknowledgement`` as text just ahead of the turn's first tool call.

    The Assist pipeline starts streaming speech when an assistant message has
    text and then a tool call, so this is what a voice satellite says while
    the tools run instead of staying silent (#671). Skipped when the model
    already wrote text before the call (it says something itself), and used
    at most once per turn. The text lives only in chat_log, never in the
    graph's thread, so the model never sees it.
    """
    wrote_text = False
    async with contextlib.aclosing(deltas):
        async for delta in deltas:
            if delta.get("role"):
                wrote_text = False
            if str(delta.get("content") or "").strip():
                wrote_text = True
            if delta.get("tool_calls") and acknowledgement:
                if not wrote_text:
                    # The trailing space keeps the answer that follows the
                    # tools from running into this sentence in the TTS text.
                    yield AssistantContentDeltaDict(content=f"{acknowledgement} ")
                acknowledgement = ""
            yield delta


async def _stream_langgraph_to_ha(  # noqa: PLR0912
    event_stream: AsyncIterable[Mapping[str, Any]],
    _agent_id: str,
) -> AsyncGenerator[AssistantContentDeltaDict | ToolResultContentDeltaDict]:
    """
    Transform LangGraph astream_events into HA ChatLog deltas.

    Filters for events from the 'agent' node for tokens/tool-calls and the
    'action' node for tool results.
    """
    # pending_tool_map survives across multiple model turns (iterations) within
    # this generator to handle partial-result cases where some tools return results
    # and others don't. It is cleared only after synthetic rejections are yielded
    # at the end of an 'action' node chain.
    pending_tool_map: dict[str, ToolCall] = {}

    # unidentified_call_ids tracks ULIDs generated for tool calls that lacked
    # native IDs. This ensures we can correlate ToolMessages from the 'action'
    # node back to the correct HA ToolInput entry even when the LLM provider
    # (e.g. local models) drops the ID.
    unidentified_call_ids: deque[str] = deque()

    # track the current role to avoid yielding redundant 'role' deltas that
    # might cause the HA frontend to reset the message content during loops.
    active_role: str | None = None

    # Tracks whether any text was delivered via on_chat_model_stream in the
    # current model turn. Providers that don't emit on_chat_model_stream (e.g.
    # Ollama, Gemini, or any provider with streaming disabled) never fire these
    # events, so text must be extracted from on_chat_model_end instead.
    text_streamed_in_turn: bool = False
    think_filter = _ThinkStreamFilter()

    try:
        async for event in event_stream:
            metadata = cast("dict[str, Any]", event.get("metadata", {}))
            node = metadata.get("langgraph_node") or event.get("name")
            event_type = event.get("event")

            if _reasoning_sent_apart(event) and (
                held := think_filter.reasoning_separated()
            ):
                text_streamed_in_turn = True
                yield AssistantContentDeltaDict(content=held)

            for delta in think_filter.filter(
                event_type,
                _process_stream_event(event, pending_tool_map, unidentified_call_ids),
                metadata,
            ):
                new_role = delta.get("role")
                if new_role == "assistant" and active_role == "assistant":
                    continue
                if new_role:
                    active_role = new_role
                if delta.get("content"):
                    text_streamed_in_turn = True
                yield delta

            # Reset the per-turn flag at the start of each model call, after
            # the filter released what an abandoned call held (#1019): that
            # text is the previous call's, and a non-streaming fallback's
            # answer must still be sent below.
            if node == "agent" and event_type == "on_chat_model_start":
                text_streamed_in_turn = False

            # Non-streaming fallback: providers that don't emit on_chat_model_stream
            # only produce on_chat_model_start and on_chat_model_end — no chunks
            # fire, so no text was streamed. For text-only responses, yield the
            # full content from the end event so the chat_log is populated.
            if (
                node == "agent"
                and event_type == "on_chat_model_end"
                and not text_streamed_in_turn
                and (text := _nonstreaming_text(event))
                and (text := extract_final(text, collapse_whitespace=False))
            ):
                text_streamed_in_turn = True
                yield AssistantContentDeltaDict(content=text)
    except (GeneratorExit, asyncio.CancelledError):
        # Stop iteration on cancellation or closure.
        raise
    except HomeAssistantError:
        # Application-level failure (e.g. model timeout) — not a generator bug.
        # Re-raise so _async_run_astream can handle recovery and user messaging.
        # Text a short think hold kept back streamed before #1019: still sent.
        if tail := think_filter.abandon():
            yield AssistantContentDeltaDict(content=tail)
        raise
    except Exception:
        _LOGGER.exception("Error in LangGraph streaming transformation generator.")
        # Persistence guard: flush pending tools as synthetic rejections so HA
        # doesn't hang waiting for results that will never arrive due to the error.
        for delta in _get_synthetic_rejections(
            pending_tool_map, "Tool execution failed mid-stream."
        ):
            yield delta
        raise
    finally:
        pending_tool_map.clear()
        unidentified_call_ids.clear()


class MultiLLMAPI:
    """Wrapper to route tool calls across multiple LLM APIs."""

    def __init__(
        self,
        apis: dict[str, llm.APIInstance],
        routing_map: dict[str, str],
        remote_home_assistants: frozenset[str] | None = None,
    ) -> None:
        """Initialize the wrapper."""
        self.apis = apis
        self.routing_map = routing_map
        # The APIs that are a remote Home Assistant, judged on every tool they
        # offer, before the user's exclusions (#840 review). None: not judged.
        self.remote_home_assistants = remote_home_assistants
        # The name the agent sees for each remote tool, fixed for the request
        # so no two clash (#843).
        self.tool_aliases = build_remote_aliases(self)

    @property
    def api_prompt(self) -> str:
        """Return the concatenated API prompts."""
        return "\n".join(api.api_prompt for api in self.apis.values() if api.api_prompt)

    @property
    def custom_serializer(self) -> Callable[[Any], Any] | None:
        """Return the custom serializer from the first available API."""
        for api in self.apis.values():
            if api.custom_serializer:
                return api.custom_serializer
        return None

    async def async_call_tool(self, tool_input: llm.ToolInput) -> Any:
        """Route the tool call to the specific provider using the routing map."""
        api_id = self.routing_map.get(tool_input.tool_name)
        if not api_id:
            # Fallback for unexpected calls
            for api in self.apis.values():
                try:
                    return await api.async_call_tool(tool_input)
                except (HomeAssistantError, vol.Invalid):
                    continue
            msg = f"No routing target for {tool_input.tool_name}"
            raise HomeAssistantError(msg)

        api = self.apis.get(api_id)
        if not api:
            msg = f"API {api_id} not available for {tool_input.tool_name}"
            raise HomeAssistantError(msg)

        # A remote Home Assistant's tool reaches the agent under its server's
        # name; its API knows it by its own (#843).
        own_name = api_tool_name(self, api_id, tool_input.tool_name)
        if own_name != tool_input.tool_name:
            tool_input = llm.ToolInput(
                tool_name=own_name, tool_args=tool_input.tool_args, id=tool_input.id
            )
        return await api.async_call_tool(tool_input)


def _format_tool_keys_for_log(keys: set[str], limit: int = 10) -> str:
    """
    Sanitize and truncate tool strings for log output.

    Accepts either composite ``api_id::name`` index keys or bare tool names —
    the exclusion log line already carries its ``api_id`` as its own field, so
    it passes names. Nothing here parses the string; it only sanitizes and
    truncates, so both shapes are equally valid input.

    Tool names can originate from remote MCP servers; strip non-printable
    characters (log-line forgery) and cap the rendered list (log spam). The
    per-string half of that is ``sanitize_tool_text``, shared with the options
    form's exclusion picker so both renderers of this untrusted text agree.
    """
    safe = [sanitize_tool_text(key) for key in sorted(keys)[:limit]]
    rendered = ", ".join(safe)
    if len(keys) > limit:
        rendered += f", … (+{len(keys) - limit} more)"
    return rendered


async def _run_tool_index_background(
    *,
    index_tasks: list[Any],
    tool_hashes: dict[str, str],
    rd: HGAData,
    hass: HomeAssistant,
) -> None:
    """
    Batch tool indexing into the store and update hashes on success.

    Cancelled by the entry unload before the pool closes, and by an
    embedding-provider switch; a cancel leaves the index neither ready nor
    failed, so the next pass indexes again.
    """
    try:
        if index_tasks:
            await gather_store_puts_in_chunks(index_tasks)
        rd.tool_content_hashes.update(tool_hashes)
        rd.tool_index_ready = True
        _LOGGER.info(
            "Tool index ready: %d tool(s) indexed/updated.",
            len(tool_hashes),
        )
        # The sensor reports the total indexed count, not the batch size.
        async_dispatcher_send(
            hass, SIGNAL_TOOL_INDEX_UPDATED, "ready", len(rd.tool_content_hashes)
        )
    except asyncio.CancelledError:
        _LOGGER.debug("Tool index write cancelled by the entry unload.")
        raise
    except EmbeddingsCircuitOpenError as err:
        # A slow model load or a frozen server (#969), or a breaker between
        # tries (one chunk's call refused while another tries the member), is
        # not a failed index: it is built again once the provider is tried.
        rd.tool_index_retry_after = monotonic() + EMBEDDING_TIMEOUT_HOLD_S
        _LOGGER.warning(
            "Tool index not built yet; built again on a turn after %.0f s: %s",
            EMBEDDING_TIMEOUT_HOLD_S,
            err,
        )
        async_dispatcher_send(hass, SIGNAL_TOOL_INDEX_UPDATED, "stale", 0)
    except Exception:
        _LOGGER.exception("Global tool index background task failed")
        if rd.tool_index_rearmed:
            # A held embedding fallback was admitted while this ran (#857):
            # the next pass builds the index again.
            async_dispatcher_send(hass, SIGNAL_TOOL_INDEX_UPDATED, "stale", 0)
        else:
            rd.tool_index_failed = True
            async_dispatcher_send(hass, SIGNAL_TOOL_INDEX_UPDATED, "failed", 0)
    finally:
        rd.tool_indexing_in_progress = False
        rd.tool_index_rearmed = False


async def async_setup_entry(
    hass: HomeAssistant,  # noqa: ARG001
    config_entry: HGAConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up conversation entities."""
    agent = HGAConversationEntity(config_entry)
    async_add_entities([agent])


# What a speaker sensor reports when it heard nobody it knows.
_NO_SPEAKER_STATES = frozenset({"", "none", STATE_UNKNOWN, STATE_UNAVAILABLE})
# Characters that could break out of the quoted name in the prompt.
_SPEAKER_NAME_UNSAFE = re.compile(
    r"[\x00-\x1f\x7f\"`{}<>\[\]\u201c\u201d\u201e\u00ab\u00bb]"
)


def _clean_speaker_name(value: str) -> str:
    """Return a recognized voice's name, safe to quote in the system prompt."""
    name = _SPEAKER_NAME_UNSAFE.sub("", " ".join(value.split()))
    return name[:SPEAKER_NAME_MAX_CHARS].strip()


class TurnIdentity(TypedDict):
    """Who a turn runs as: the run config's identity keys (_turn_identity)."""

    thread_id: str
    voice_conversation: str | None
    voice_thread: str | None
    user_id: str
    has_memory_user: bool
    pin_owner: str | None


@dataclasses.dataclass(frozen=True)
class Speaker:
    """Who a voice-recognizing satellite heard; name is None for an unknown voice."""

    name: str | None
    person: str | None = None
    user: str | None = None

    @property
    def key(self) -> str:
        """Name the speaker's history: the person when known, else the voice."""
        return self.person or self.name or STATE_UNKNOWN


def _turn_input(messages: list[AnyMessage]) -> State:
    """
    Return the graph input that starts a turn.

    Every key given here replaces what the conversation's checkpoint holds, so
    the per-turn fields are reset and ``summary`` is left out: giving it as ""
    wiped the summary of the trimmed turns at the start of every turn, before
    the agent read it (#1048).
    """
    return {
        "messages": messages,
        "chat_model_usage_metadata": {},
        "messages_to_remove": [],
        "selected_tools": [],
        "tool_routing_map": {},
        "turn_memories": {},
    }


class HGAConversationEntity(conversation.ConversationEntity, AbstractConversationAgent):
    """Home Generative Assistant conversation agent."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supports_streaming = True

    def __init__(self, entry: ConfigEntry) -> None:
        """Initialize the agent."""
        self.entry = entry
        self._attr_unique_id = entry.entry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer="Lindo St. Angel",
            model="Home Generative Agent",
            entry_type=dr.DeviceEntryType.SERVICE,
        )
        # CONTROL tells Home Assistant this agent controls entities.  Its only
        # consumer is assist_pipeline, which uses it to route *state questions*
        # and media search to the agent instead of answering them locally --
        # this agent has GetLiveContext, so it gives better answers than the
        # built-in sentence matcher.
        #
        # It is NOT a security control.  The filter it installs is a reject
        # list, so every other intent -- including HassTurnOn/HassTurnOff on a
        # lock -- is still handled locally when "Prefer handling commands
        # locally" is on, whatever this flag says.  Guarding that combination
        # is the repair issue raised in async_added_to_hass, not this line.
        #
        # An absent key means "use Assist" to every other reader (entries
        # migrated to v6.2 always carry it); active_llm_api_ids is the single
        # definition of that.
        if active_llm_api_ids(self.entry.runtime_data.options):
            self._attr_supported_features = (
                conversation.ConversationEntityFeature.CONTROL
            )

        self.tz = dt_util.get_default_time_zone()
        self._warned_speaker_sensors: set[str] = set()
        self._warned_speaker_heard_at: set[str] = set()

    async def async_added_to_hass(self) -> None:
        """When entity is added to Home Assistant."""
        await super().async_added_to_hass()
        conversation.async_set_agent(self.hass, self.entry, self)
        # Warn if a pipeline routing to this agent has "Prefer handling
        # commands locally" on while a critical-action PIN is configured: Home
        # Assistant then executes lock/unlock itself and this agent's PIN gate
        # never runs.  Runs here rather than in __init__ because it needs
        # self.entity_id, which only exists once the entity is registered.
        #
        # Re-evaluated on every setup and reload.  Changing the pipeline
        # setting alone does not reload this entry, so the issue clears on the
        # next reload or restart rather than instantly -- acceptable for a
        # warning, and it never reports a conflict that has stopped existing
        # without the user having touched something.
        async_check_pin_pipeline_conflict(
            self.hass,
            self.entry.entry_id,
            self.entity_id,
            pin_enabled=resolve_critical_action_policy(
                self.entry.runtime_data.options
            ).enabled,
        )
        # Kick off tool indexing at startup so the index is ready before the first
        # user query. Construct a minimal LLMContext — no live ConversationInput needed
        # because async_get_apis / tool discovery only uses platform/assistant.
        startup_llm_context = llm.LLMContext(
            platform=DOMAIN,
            context=None,
            language=self.hass.config.language,
            assistant=conversation.DOMAIN,
            device_id=None,
        )
        await self._async_index_tools(startup_llm_context, self.entry.runtime_data)

    async def async_will_remove_from_hass(self) -> None:
        """When entity will be removed from Home Assistant."""
        conversation.async_unset_agent(self.hass, self.entry)
        await super().async_will_remove_from_hass()

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return a list of supported languages."""
        return MATCH_ALL

    def _async_get_message_history(
        self, chat_log: conversation.ChatLog
    ) -> list[HumanMessage | AIMessage]:
        """
        Return the chat_log turns that the agent's own thread does not hold yet.

        The LangGraph checkpointer already persists, in full, every turn this
        entity handled: the thread is keyed on the conversation_id (with a
        recognized voice, per voice, and the caller ignores this result). The only
        chat_log content worth ingesting is therefore what ANOTHER agent added
        to the same conversation — Home Assistant's built-in agent answering a
        quick local command on a shared pipeline, say — because the checkpointer
        never saw it. Re-ingesting one of our own turns appends a second copy
        under a fresh message id, and that stale copy then sits directly before
        the new request, which the model frequently answers instead of the new
        question (issue #621).

        Turns are grouped from each UserContent. A turn is ours when its final
        entry is an AssistantContent we wrote: HA's built-in agent stamps its
        tool_calls and ToolResultContent with the pipeline's agent id (ours, on
        an HGA pipeline) but speaks the result under its own id, so only the
        last entry tells the two apart. Every foreign turn BEFORE our latest
        own turn was ingested when that turn ran, so only the foreign turns
        after it are new; the walk is stateless and per-conversation by
        construction. The trailing user-only turn is the current request,
        which the caller appends. Ingested messages carry an id derived from
        their chat_log position, so a turn that failed or was cancelled before
        it could leave our mark only upserts the same messages next time.

        A foreign turn that used tools contributes only the user's message.
        A tool-using turn writes three entries — tool_calls, ToolResultContent,
        then the spoken text — and the spoken text alone ("Turned on the
        light") is indistinguishable from a turn that answered without acting.
        Ingesting it teaches the model that such a request is answered with
        prose and no tool call, after which every device command silently
        becomes a lie (issue #588).
        """
        turns: list[list[tuple[int, Any]]] = []
        for index, m in enumerate(chat_log.content):
            if isinstance(m, conversation.UserContent):
                turns.append([(index, m)])
            elif turns and isinstance(
                m, conversation.AssistantContent | conversation.ToolResultContent
            ):
                turns[-1].append((index, m))

        # The last chat_log entry is the current user request; the caller adds it.
        if turns and len(turns[-1]) == 1:
            turns.pop()

        def _is_own(turn: list[tuple[int, Any]]) -> bool:
            _, last = turn[-1]
            return (
                isinstance(last, conversation.AssistantContent)
                and last.agent_id == self.entity_id
            )

        def _used_tools(turn: list[tuple[int, Any]]) -> bool:
            # `is not None` keeps the #588 inclusion predicate exactly: an
            # empty-but-present tool_calls list still marks the turn.
            return any(
                isinstance(entry, conversation.ToolResultContent)
                or entry.tool_calls is not None
                for _, entry in turn[1:]
            )

        last_own = max((i for i, turn in enumerate(turns) if _is_own(turn)), default=-1)

        def _message_id(index: int) -> str:
            return f"chat_log:{chat_log.conversation_id}:{index}"

        message_history: list[HumanMessage | AIMessage] = []
        for turn in turns[last_own + 1 :]:
            index, user = turn[0]
            message = _convert_content(user, _message_id(index))
            if _used_tools(turn):
                # The question alone reads as still unanswered, and a small
                # model answers every such question again in its next reply,
                # claiming actions it never took (issue #671; qwen3:8b 6/6).
                # Saying in the USER message that it was handled, and how,
                # stops that and keeps "turn it off" resolvable, without the
                # assistant-prose shape #588 removed (0/6, 6/6 tool calls).
                message.content = _handled_elsewhere(
                    str(message.content), _spoken_answer(turn)
                )
                message_history.append(message)
                continue
            message_history.append(message)
            message_history.extend(
                _convert_content(entry, _message_id(index)) for index, entry in turn[1:]
            )

        return message_history

    async def _async_init_llm_apis(self, llm_context: llm.LLMContext) -> MultiLLMAPI:
        """Load and validate configured LLM APIs, returning a MultiLLMAPI instance."""
        hass = self.hass
        options = self.entry.runtime_data.options

        active_api_ids = active_llm_api_ids(options)
        # Single enforcement point for the per-tool exclusion list: every
        # downstream consumer (tool binding, the RAG fallback set, the live-tool
        # filter, and dispatch through APIInstance.async_call_tool) reads
        # `.tools` off these instances, so an excluded tool is unreachable
        # rather than merely unadvertised.
        excluded = tool_exclusions(options)

        active_apis: dict[str, llm.APIInstance] = {}
        remote_home_assistants: set[str] = set()
        failed_apis: list[str] = []
        admin_only_apis: list[str] = []
        admin_api_ids = {
            api.id for api in llm.async_get_apis(hass) if llm_api_requires_admin(api)
        }
        for api_id in active_api_ids:
            try:
                api = await llm.async_get_api(hass, api_id, llm_context)
            except Unauthorized:
                if api_id not in admin_api_ids:
                    _LOGGER.warning("Could not load LLM API: %s", api_id)
                    failed_apis.append(api_id)
                    continue
                # An admin-only API on a turn with no admin user, such as a
                # voice satellite's: Home Assistant refuses it, and the turn
                # goes on with the other APIs (#918).
                _LOGGER.debug(
                    "Not loading LLM API %s: this turn's user is not an admin",
                    api_id,
                )
                admin_only_apis.append(api_id)
                continue
            except HomeAssistantError:
                _LOGGER.warning("Could not load LLM API: %s", api_id)
                failed_apis.append(api_id)
                continue
            if is_remote_home_assistant(api_id, api):
                remote_home_assistants.add(api_id)
            api, dropped = filter_excluded_tools(api_id, api, excluded)
            if dropped:
                _LOGGER.debug(
                    "Excluded %d tool(s) of API %s: %s",
                    len(dropped),
                    api_id,
                    _format_tool_keys_for_log(set(dropped)),
                )
            active_apis[api_id] = api

        if not active_apis:
            msg = (
                "No LLM APIs could be loaded. "
                + (f"Failed: {', '.join(failed_apis)}. " if failed_apis else "")
                + (
                    f"For admin users only: {', '.join(admin_only_apis)}. "
                    if admin_only_apis
                    else ""
                )
                + f"Configured: {', '.join(active_api_ids)}"
            )
            raise HomeAssistantError(msg)

        return MultiLLMAPI(active_apis, {}, frozenset(remote_home_assistants))

    def _network_audit_available(self) -> bool:
        """
        Return True when ``audit_home_security`` can answer.

        Sentinel must be running with its network audit on. Gates the tool's
        dispatch table, its index entry, and the system-prompt instruction
        together so the model is never told to call a tool it cannot be given.
        """
        runtime_data = self.entry.runtime_data
        return runtime_data.sentinel is not None and bool(
            runtime_data.options.get(
                CONF_SENTINEL_NETWORK_ENABLED, RECOMMENDED_SENTINEL_NETWORK_ENABLED
            )
        )

    def _async_get_all_tools(
        self, active_apis: dict[str, llm.APIInstance]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Aggregate HA tools and LangChain-native tools."""
        options = self.entry.runtime_data.options

        tools = (
            [
                format_tool(tool, api.custom_serializer)
                for api in active_apis.values()
                for tool in api.tools
            ]
            if active_apis
            else []
        )

        # Add LangChain-native tools (wired in graph via config).
        langchain_tools: dict[str, Any] = {
            "get_and_analyze_camera_image": get_and_analyze_camera_image,
            "get_camera_last_events": get_camera_last_events,
            "get_camera_history": get_camera_history,
            "upsert_memory": upsert_memory,
            "list_memories": list_memories,
            "forget_memory": forget_memory,
            "get_entity_history": get_entity_history,
            "confirm_sensitive_action": confirm_sensitive_action,
            "alarm_control": alarm_control,
            "resolve_entity_ids": resolve_entity_ids,
            "write_yaml_file": write_yaml_file,
        }
        if not options.get(CONF_SCHEMA_FIRST_YAML, False):
            langchain_tools["add_automation"] = add_automation
        if self._network_audit_available():
            langchain_tools["audit_home_security"] = audit_home_security
        tools.extend(langchain_tools.values())

        return tools, langchain_tools

    def _async_render_system_prompt(
        self,
        llm_context: llm.LLMContext,
        user_name: str | None,
        llm_api: MultiLLMAPI,
        *,
        has_tools: bool,
    ) -> tuple[str, str]:
        """
        Render the system instructions as a (stable, volatile) pair.

        The stable part — instructions, timezone, the PIN and YAML-mode
        guidance, the tool-subset and tool-error rules, the LLM APIs'
        exposed-entity context — is identical from one turn to the next and
        forms the prefix a cloud provider can serve from cache. The volatile
        part is Home Assistant's date/time line, which changes every second and
        therefore must come *after* the stable part (issue #617); the graph
        appends the other per-turn context (memories, summary) behind it.
        """
        options = self.entry.runtime_data.options

        pin_enabled = options.get(CONF_CRITICAL_ACTION_PIN_ENABLED, False)
        critical_prompt = CRITICAL_ACTION_PROMPT if pin_enabled else ""
        schema_prompt = (
            SCHEMA_FIRST_YAML_PROMPT
            if options.get(CONF_SCHEMA_FIRST_YAML, False)
            else ""
        )
        tool_error_prompt = TOOL_CALL_ERROR_SYSTEM_MESSAGE if has_tools else ""
        tool_subset_prompt = TOOL_SUBSET_PROMPT if has_tools else ""
        push_service = str(options.get(CONF_NOTIFY_SERVICE) or "").strip()
        push_prompt = (
            AUTOMATION_PUSH_SERVICE_PROMPT.format(
                service=normalize_notify_service(push_service)
            )
            if has_tools and push_service
            else ""
        )
        audit_prompt = (
            NETWORK_AUDIT_TOOL_PROMPT
            if has_tools and self._network_audit_available()
            else ""
        )
        variables = {
            "ha_name": self.hass.config.location_name,
            "user_name": user_name,
            "llm_context": llm_context,
        }
        try:
            stable = template.Template(
                (
                    options.get(CONF_PROMPT, llm.DEFAULT_INSTRUCTIONS_PROMPT)
                    + f"\nYou are in the {self.tz} timezone."
                    + critical_prompt
                    + schema_prompt
                    + audit_prompt
                    + tool_subset_prompt
                    + tool_error_prompt
                    + push_prompt
                ),
                self.hass,
            ).async_render(variables, parse_result=False)
            volatile = template.Template(llm.DATE_TIME_PROMPT, self.hass).async_render(
                variables, parse_result=False
            )
        except TemplateError as err:
            _LOGGER.exception("Error rendering prompt")
            msg = f"Error rendering prompt: {err}"
            raise HomeAssistantError(msg) from err

        stable_parts = [stable]
        if llm_api:
            stable_parts.append(llm_api.api_prompt)

        return "\n".join(stable_parts), volatile.strip()

    async def _async_speaker(
        self, device_id: str | None, *, request_at: datetime | None = None
    ) -> Speaker | None:
        """
        Return who is speaking, when the requesting device recognizes voices.

        The user picks the sensors that name a recognized voice, from any
        integration. Only a picked sensor on the requesting device counts, so a
        request typed elsewhere never picks up the last name heard. A device
        without one gives None; one that heard no known voice gives a Speaker
        without a name.
        """
        sensors = self.entry.runtime_data.options.get(CONF_SPEAKER_SENSORS) or []
        if not device_id or not sensors:
            return None
        registry = er.async_get(self.hass)
        self._warn_unusable_speaker_sensors(sensors, registry)
        sensor = next(
            (
                entity_id
                for entity_id in sensors
                if (entry := registry.async_get(entity_id))
                and entry.device_id == device_id
            ),
            None,
        )
        if sensor is None:
            return None
        state = self.hass.states.get(sensor)
        if (
            self.entry.runtime_data.options.get(CONF_VOXPRINT_WAIT, False)
            and state is not None
            and state.state == STATE_UNKNOWN
            and (entry := registry.async_get(sensor)) is not None
            and entry.platform == "voxprint"
            and state.attributes.get("error") == "listening"
        ):
            state = await self._async_wait_for_voxprint(sensor, state)
        if state is None:
            return Speaker(name=None)
        value = state.state.strip()
        if value.casefold() in _NO_SPEAKER_STATES:
            # Checked first: a source may clear heard_at along with the name.
            return Speaker(name=None)
        if "heard_at" in state.attributes and not self._speaker_heard_at_is_fresh(
            sensor, state.attributes["heard_at"], request_at or dt_util.utcnow()
        ):
            return Speaker(name=None)
        return await self._async_person_speaker(value) or Speaker(
            name=_clean_speaker_name(value) or None
        )

    async def _async_wait_for_voxprint(
        self, sensor: str, initial: HAState
    ) -> HAState | None:
        """Wait up to 200 ms for the current listening turn to finish."""
        result: asyncio.Future[HAState | None] = (
            asyncio.get_running_loop().create_future()
        )

        @callback
        def state_changed(event: Event[EventStateChangedData]) -> None:
            if result.done():
                return
            new_state = event.data["new_state"]
            # A fresh listening transition belongs to a later request.
            if event.data["old_state"] is not initial or (
                new_state is not None
                and new_state.state == STATE_UNKNOWN
                and new_state.attributes.get("error") == "listening"
            ):
                result.set_result(initial)
            else:
                result.set_result(new_state)

        unsubscribe = async_track_state_change_event(self.hass, [sensor], state_changed)
        try:
            return await asyncio.wait_for(result, timeout=0.2)
        except TimeoutError:
            return initial
        finally:
            unsubscribe()

    def _speaker_heard_at_is_fresh(
        self, sensor: str, value: object, request_at: datetime
    ) -> bool:
        """Check the sensor timestamp against the time HGA received the request."""
        heard_at = None
        try:
            if isinstance(value, str):
                heard_at = dt_util.parse_datetime(value)
            elif isinstance(value, datetime):
                heard_at = value
            if heard_at is not None and heard_at.utcoffset() is not None:
                age = (request_at - dt_util.as_utc(heard_at)).total_seconds()
                if age >= -SPEAKER_HEARD_MAX_AHEAD_SECONDS:
                    return age <= SPEAKER_HEARD_MAX_AGE_SECONDS
        except (ValueError, OverflowError):
            pass
        if sensor not in self._warned_speaker_heard_at:
            self._warned_speaker_heard_at.add(sensor)
            _LOGGER.warning(
                "Speaker recognition sensor %s has an invalid heard_at timestamp. "
                "Expected a datetime with a time zone that is not in the future.",
                sensor,
            )
        return False

    def _warn_unusable_speaker_sensors(
        self, sensors: list[str], registry: er.EntityRegistry
    ) -> None:
        """Log once a picked sensor that can never apply to a request."""
        for entity_id in sensors:
            entry = registry.async_get(entity_id)
            if entry is not None and entry.device_id is not None:
                continue
            if entity_id not in self._warned_speaker_sensors:
                self._warned_speaker_sensors.add(entity_id)
                _LOGGER.warning(
                    "Speaker recognition sensor %s is ignored: it does not exist "
                    "or is not attached to a device.",
                    entity_id,
                )

    async def _async_person_speaker(self, value: str) -> Speaker | None:
        """
        Return the Home Assistant person a recognized voice belongs to.

        The satellite knows only the name it was taught, so the person is
        matched by entity id or person id, then by name. A name two people share
        matches neither, since a wrong guess would hand over the other's
        memories. A person makes the voice the same speaker across satellites
        and, through the linked user, gives the voice that user's long-term
        memories.
        """
        wanted = value.casefold()
        persons = self.hass.states.async_all("person")
        matches = [
            person
            for person in persons
            if wanted
            in (
                person.entity_id.casefold(),
                str(person.attributes.get("id", "")).casefold(),
            )
        ] or [
            person
            for person in persons
            if wanted == str(person.attributes.get("friendly_name", "")).casefold()
        ]
        if len(matches) != 1:
            return None
        person = matches[0]
        attrs = person.attributes
        user_id = attrs.get("user_id")
        user = await self.hass.auth.async_get_user(user_id) if user_id else None
        return Speaker(
            name=_clean_speaker_name(str(attrs.get("friendly_name") or value))
            or person.entity_id,
            person=person.entity_id,
            user=user.name if user else None,
        )

    @staticmethod
    def _speaker_prompt(speaker: Speaker | None) -> str:
        """Say who is speaking; it changes between turns, so it is volatile."""
        if speaker is None:
            return ""
        if speaker.name is None:
            return SPEAKER_UNKNOWN_PROMPT
        prompt = SPEAKER_KNOWN_PROMPT.format(name=speaker.name)
        if speaker.person:
            prompt += " " + SPEAKER_PERSON_PROMPT.format(person=speaker.person)
        return prompt

    @staticmethod
    def _memory_user(user_name: str | None, speaker: Speaker | None) -> str | None:
        """
        Return whose long-term memories the turn reads and writes.

        A logged-in user wins. A satellite request has none, so a voice linked to
        a person with a login uses that user's memories. It grants nothing:
        requester_is_admin comes from the logged-in user only.
        """
        if user_name:
            return user_name
        return speaker.user if speaker else None

    @classmethod
    def _memory_namespace(
        cls, user_name: str | None, speaker: Speaker | None
    ) -> tuple[str, bool]:
        """
        Return the turn's memory namespace label and whether it is a user's own.

        A turn with no memory user (an automation, an unrecognized voice) runs
        as "robot", whose memories everyone shares. A user name that cleans to
        "robot" or to nothing is not a memory user of its own either (#1015).
        """
        clean = memory_store_user(cls._memory_user(user_name, speaker))
        return clean, clean != SHARED_MEMORY_USER

    @staticmethod
    def _pin_owner(
        user_name: str | None, waiting_prompt: Mapping[str, Any] | None
    ) -> str | None:
        """
        Return the user this turn may answer a waiting PIN prompt for, if any.

        A reply that follows a voice's prompt is checked as the user who asked for
        the action, whichever voice it was attributed to; the PIN still decides.
        Only the owner check uses this, so the turn keeps its speaker's memories.
        A logged-in user is never someone else, and keeps the owner check.
        """
        if user_name or not waiting_prompt:
            return None
        return waiting_prompt.get("user")

    @classmethod
    def _turn_identity(
        cls,
        *,
        conversation_id: str,
        speaker: Speaker | None,
        thread_id: str,
        waiting_prompt: Mapping[str, Any] | None,
        user_name: str | None,
    ) -> TurnIdentity:
        """
        Return who the turn runs as: the run config's identity keys.

        ``user_id`` is the speaker's memory user, never a followed prompt's
        owner: that would hand the speaker the owner's memories (#941 review).
        ``pin_owner`` is the owner, for the PIN owner check only. Keyword-only:
        the conversation and thread ids are both strings, and swapped they
        would put every voice on one thread.
        """
        clean_user_name, has_memory_user = cls._memory_namespace(user_name, speaker)
        return TurnIdentity(
            thread_id=thread_id,
            # The satellite conversation a voice's thread belongs to: it
            # holds one PIN prompt across its voices (#974).
            voice_conversation=conversation_id if speaker else None,
            # The thread of the voice that spoke, which a PIN-only reply
            # may have left for another voice's: voices are told apart by
            # it, since every voice with no linked person is "robot".
            voice_thread=(
                cls._thread_id(conversation_id, speaker) if speaker else None
            ),
            user_id=clean_user_name,
            has_memory_user=has_memory_user,
            pin_owner=cls._pin_owner(user_name, waiting_prompt),
        )

    @staticmethod
    def _thread_id(conversation_id: str, speaker: Speaker | None) -> str:
        """
        Return the checkpointer thread: one per speaker within a conversation.

        A satellite keeps one conversation for everyone in the room, and the model
        repeats an answer it finds in its history over the speaker named in the
        prompt. Separate threads keep one person's turns from answering another's.
        """
        return f"{conversation_id}:{speaker.key}" if speaker else conversation_id

    def _turn_thread(
        self, conversation_id: str, speaker: Speaker | None, text: str
    ) -> tuple[str, dict[str, Any] | None]:
        """
        Return the thread for this turn, and the PIN prompt it answers, if any.

        A message that is only a PIN, bare or labelled ("my PIN is 1234"), may be
        the PIN for a prompt another voice was asked, so it joins the thread that
        holds the prompt (`waiting_pin_prompt`). Any other message, including a
        sentence that holds a number of PIN length, stays on its speaker's
        thread; from another voice, that leaves the prompt waiting, while the
        owner's own message still answers or abandons it.
        """
        thread_id = self._thread_id(conversation_id, speaker)
        if speaker is None:
            return thread_id, None
        prompt = waiting_pin_prompt(
            self.entry.runtime_data.pending_actions, conversation_id, text
        )
        return (prompt["thread_id"], prompt) if prompt else (thread_id, None)

    async def _async_turn_thread(
        self, conversation_id: str, speaker: Speaker | None, text: str
    ) -> tuple[str, dict[str, Any] | None]:
        """
        Return `_turn_thread`, or the prompt this sentence's PIN answers.

        A misattributed PIN said with a word the labels do not know ("sure,
        1234", "Hey Jarvis, 1234", a reply in another language) would stay on
        the speaker's thread and be saved in that voice's history. When such a
        message holds one number of PIN length and another voice's prompt is
        waiting, the number is checked against the PIN hash: only the real PIN
        follows the prompt, so a sentence that holds some other number still
        stays with its speaker and costs the prompt none of its attempts. Such
        checks and the prompt's wrong PINs together are capped at
        MAX_PIN_ATTEMPTS, and repeating the request while it waits keeps the
        count (register_pending_action), so none run once the PIN is locked
        out and a waiting request takes at most MAX_PIN_ATTEMPTS of them.
        """
        thread_id, prompt = self._turn_thread(conversation_id, speaker, text)
        if speaker is None or prompt is not None:
            return thread_id, prompt
        digits = pin_length_number(text)
        if digits is None:
            return thread_id, None
        pending = self.entry.runtime_data.pending_actions
        prompt = newest_pin_prompt(pending, conversation_id)
        options = self.entry.runtime_data.options
        pin_hash = options.get(CONF_CRITICAL_ACTION_PIN_HASH, "")
        salt = options.get(CONF_CRITICAL_ACTION_PIN_SALT, "")
        if prompt is None or prompt.get("thread_id") == thread_id:
            return thread_id, None
        checks = int(prompt.get("sentence_checks", 0) or 0)
        wrong_pins = int(prompt.get("attempts", 0) or 0)
        if not pin_hash or not salt or checks + wrong_pins >= MAX_PIN_ATTEMPTS:
            return thread_id, None
        prompt["sentence_checks"] = checks + 1
        # PBKDF2: off the event loop. It runs only while another voice's
        # prompt waits and the labels rejected a PIN-length number.
        matched = await self.hass.async_add_executor_job(
            functools.partial(verify_pin, digits, hashed=pin_hash, salt=salt)
        )
        # The prompt may have been answered or replaced during the hash.
        if not matched or newest_pin_prompt(pending, conversation_id) is not prompt:
            return thread_id, None
        return prompt["thread_id"], prompt

    async def _async_run_ainvoke(
        self,
        app: Any,
        input_data: State,
        config: RunnableConfig,
        chat_log: conversation.ChatLog,
        tools: list[dict[str, Any]] | None,
    ) -> None:
        """Handle the non-streaming ainvoke path."""
        options = self.entry.runtime_data.options
        hass = self.hass

        try:
            response = await app.ainvoke(input=input_data, config=config)
        except Exception as err:
            _LOGGER.exception("LangGraph error during conversation processing.")
            # Leave our mark on the turn even though it failed. LangGraph
            # checkpoints the input before the first node runs, so the thread
            # already holds this request and any foreign history prepended to
            # it; without an own entry HA drops the whole turn from chat_log as
            # one with no assistant message, and _async_get_message_history
            # would see no boundary next turn (issue #621, review finding).
            chat_log.async_add_assistant_content_without_tools(
                conversation.AssistantContent(
                    agent_id=self.entity_id,
                    content=_streaming_failure_content(err),
                )
            )
            if isinstance(err, HomeAssistantError):
                msg = f"Something went wrong: {err}"
                raise HomeAssistantError(msg) from err
            raise HomeAssistantError(_streaming_failure_content(err)) from err

        trace.async_conversation_trace_append(
            trace.ConversationTraceEventType.AGENT_DETAIL,
            {"messages": response["messages"], "tools": tools or None},
        )

        _LOGGER.debug("====== End of run (ainvoke) ======")

        # Backfill chat_log with the messages produced this turn so HA's
        # "Show Details" panel renders the full tool call / result chain.
        # ainvoke returns the whole checkpointed thread, not input plus output,
        # so slicing by the input length would replay earlier turns' replies
        # into chat_log once the thread holds more than this turn. Net-new is
        # everything after the current request, found by the id stamped on it.
        # The request is absent only when this turn's own trim-and-summarize
        # removed it; the final reply is then all Show Details can carry.
        thread = response["messages"]
        request_id = input_data["messages"][-1].id
        request_index = next(
            (i for i in range(len(thread) - 1, -1, -1) if thread[i].id == request_id),
            None,
        )
        if request_index is None:
            _LOGGER.debug("Request was summarized away; backfilling the reply only.")
            new_messages = thread[-1:]
        else:
            new_messages = thread[request_index + 1 :]

        # Guard: async_get_result_from_chat_log requires last entry to be
        # AssistantContent, which means the last new message must be an
        # AIMessage.
        if not new_messages or not isinstance(new_messages[-1], AIMessage):
            last = new_messages[-1] if new_messages else None
            if isinstance(last, ToolMessage):
                # A turn ends on a tool round by design: a confirmation
                # refused before the user was asked for the PIN (graph.py,
                # `_after_tools`), the round-limit guard with a PIN line to
                # follow, or an empty model reply with a PIN line to follow
                # (`_empty_reply_fallback`, #1013). _async_finish_reply
                # adds the reply: the PIN lines, or an apology when there
                # are none.
                _LOGGER.debug("Turn ended on a tool round (%s).", last.name)
            else:
                _LOGGER.error(
                    "LangGraph response did not end with AIMessage (got %s).",
                    type(last) if last is not None else "empty",
                )
            # Show Details still gets the chain.
            _populate_chat_log_from_response(
                chat_log, self.entity_id, list(new_messages)
            )
            return

        # Post-process the final LLM text (entity ID resolution, YAML conversion).
        final_content = new_messages[-1].content
        if isinstance(final_content, str):
            # Only schema-first YAML turns come here; every other turn streams.
            if options.get(CONF_SCHEMA_FIRST_YAML, False):
                final_content = _maybe_fix_dashboard_entities(final_content, hass)
                final_content = _convert_schema_json_to_yaml(
                    final_content, enabled=True
                )
            _LOGGER.debug("Final response content: %s", final_content)

        # Replace the final AIMessage content with the post-processed text so
        # Show Details reflects the same text the user hears.
        if isinstance(final_content, str):
            processed_messages: list[AnyMessage] = [
                *new_messages[:-1],
                AIMessage(
                    content=final_content,
                    tool_calls=new_messages[-1].tool_calls,
                ),
            ]
        else:
            processed_messages = list(new_messages)

        _populate_chat_log_from_response(chat_log, self.entity_id, processed_messages)

    async def _async_run_astream(  # noqa: PLR0913, PLR0915
        self,
        app: Any,
        input_data: State,
        config: RunnableConfig,
        chat_log: conversation.ChatLog,
        tools: list[dict[str, Any]] | None,
        acknowledgement: VoiceAck | None = None,
        ack_index: int | None = None,
        pin_lines_pending: Callable[[], bool] | None = None,
    ) -> bool:
        """
        Handle the streaming astream_events path; return True if it failed.

        ``ack_index`` is where a turn-start acknowledgement was committed, so
        recovery does not mistake it for the reply. ``pin_lines_pending`` says
        whether the turn's PIN lines will follow: they replace the reply, so
        the final recommit is left to them and a chat_log subscriber sees the
        reply once, and they are the reply of a turn that ended on a tool
        call, so no failure message is added for it.
        """
        hass = self.hass
        ack = acknowledgement or VoiceAck()
        tool_ack = ack.text if ack.timing == VOICE_ACK_TIMING_TOOL_CALL else ""

        async def _run_streaming_task() -> None:
            """Coroutine to drive the delta stream and ensure cancellation."""
            event_stream = app.astream_events(
                input=input_data, config=config, version="v2"
            )
            async for _ in chat_log.async_add_delta_content_stream(
                self.entity_id,
                _with_tool_acknowledgement(
                    _stream_langgraph_to_ha(event_stream, self.entity_id),
                    tool_ack,
                ),
            ):
                pass

        # Create a task for the streaming process to enable explicit cancellation
        # if the client disconnects or the conversation turn is aborted.
        stream_task = hass.async_create_task(_run_streaming_task())
        stream_error: Exception | None = None
        cancelled = False
        try:
            await stream_task
        except HomeAssistantError as err:
            # Partial content already committed — cannot roll back.
            # Log and return whatever was committed.
            stream_error = err
            _LOGGER.exception(
                "HomeAssistantError mid-stream; partial content committed."
            )
        except asyncio.CancelledError:
            # Hard kill: cancel the background graph run if the consumer has left.
            cancelled = True
            stream_task.cancel()
            raise
        except Exception as err:
            # Any other exception (e.g. GraphRecursionError, tool failure) leaves
            # the chat_log in a partial state. Log and fall through to recovery.
            stream_error = err
            _LOGGER.exception(
                "Unexpected error in streaming task; attempting state recovery."
            )
        finally:
            if not stream_task.done():
                stream_task.cancel()
                # Non-blocking wait to allow generators to close.
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await stream_task
            if cancelled or pin_lines_pending is None or not pin_lines_pending():
                _recommit_final_assistant_content(chat_log)

        try:
            final_state = await app.aget_state(config)
            trace.async_conversation_trace_append(
                trace.ConversationTraceEventType.AGENT_DETAIL,
                {
                    "messages": final_state.values.get("messages", []),
                    "tools": tools or None,
                },
            )

            # If streaming ended without committing a final AssistantContent
            # (e.g. the generator raised before the last LLM turn), recover the
            # final AIMessage from the graph state so the caller can return it.
            # Also replace partial streaming content when a model fallback
            # produced a different final response (mid-stream fallback).
            messages = final_state.values.get("messages", [])
            last_message = messages[-1] if messages else None
            # Text that arrived with a tool call was streamed with the call,
            # so a turn that ends on one has nothing to recover.
            recovered_content = (
                _normalize_ai_content(last_message.content)
                if isinstance(last_message, AIMessage) and not last_message.tool_calls
                else None
            )
            last_chat_content = _reply_entry(chat_log.content, ack_index)
            # A turn that ended on a tool call has no spoken reply yet (the
            # tool-loop guard's give-up is one): the recovered text must be
            # added and spoken, not swapped in for the tool call -- which
            # would also drop the call and, once a turn-start
            # acknowledgement has started the speech stream, never be heard.
            reply = (
                last_chat_content
                if isinstance(last_chat_content, conversation.AssistantContent)
                and not last_chat_content.tool_calls
                else None
            )
            if (
                reply is not None
                and isinstance(last_message, ToolMessage)
                and stream_error is None
                and pin_lines_pending is not None
                and pin_lines_pending()
            ):
                # Text streamed after the turn's last tool round, while the
                # graph ended on that round: a reply the graph dropped (one
                # left empty once its reasoning was removed, with a PIN line
                # to follow, #1013). It must not stay next to the PIN line. Not
                # after a failed stream: the text is then a partial answer the
                # user already has, and the model call never committed.
                chat_log.content.pop()
                reply = None
                _LOGGER.debug("Dropped streamed text the graph did not keep.")
            has_reply = reply is not None
            replace_partial = (
                reply is not None
                and recovered_content is not None
                and reply.content != recovered_content
            )
            add_recovered = not has_reply and recovered_content is not None
            if replace_partial:
                chat_log.content.pop()
                chat_log.async_add_assistant_content_without_tools(
                    conversation.AssistantContent(
                        agent_id=self.entity_id,
                        content=recovered_content,
                    )
                )
                _LOGGER.debug(
                    "Replaced partial streaming content with fallback "
                    "response from graph state."
                )
            elif add_recovered and recovered_content is not None:
                await self._async_add_spoken_reply(chat_log, recovered_content)
                _LOGGER.debug(
                    "Recovered final AssistantContent from graph state after "
                    "streaming failure."
                )
            elif not has_reply and (
                stream_error is not None
                or pin_lines_pending is None
                or not pin_lines_pending()
            ):
                # Graph state has no usable AI response (e.g. model timed out
                # before generating a reply). Emit a user-visible error message
                # so the chat UI shows something instead of a blank bubble. A
                # turn that ended by design on a tool round, with a PIN line
                # to follow, needs none (_async_finish_reply); a turn that
                # failed is still told as a failure, with the PIN line in
                # front of it (red team, 2026-10-16).
                await self._async_add_spoken_reply(
                    chat_log, _streaming_failure_content(stream_error)
                )
                _LOGGER.debug(
                    "Added fallback AssistantContent after streaming failure "
                    "with no recoverable graph state."
                )
        except ValueError:
            # Expected when no checkpointer is configured (e.g. tests)
            _LOGGER.debug("aget_state unavailable; skipping trace for streaming turn.")
        except Exception:
            _LOGGER.exception("Failed to retrieve final state for tracing.")

        await self._async_ensure_reply_after_ack(chat_log, ack_index, stream_error)
        return stream_error is not None

    async def _async_add_spoken_reply(
        self, chat_log: conversation.ChatLog, text: str
    ) -> None:
        """
        Add a reply as a delta, so a pipeline already streaming speech says it.

        Once the Assist pipeline has started streaming a turn's speech (a
        turn-start acknowledgement does that at once), it speaks only what
        arrives as chat_log deltas and skips the final result. A reply added
        directly would be shown but never heard.
        """
        await self._async_stream_text(chat_log, text)
        _recommit_final_assistant_content(chat_log)

    async def _async_stream_text(
        self, chat_log: conversation.ChatLog, text: str
    ) -> None:
        """Deliver text as one assistant delta; the stream commits it as content."""

        async def _reply() -> AsyncIterator[AssistantContentDeltaDict]:
            yield AssistantContentDeltaDict(role="assistant", content=text)

        async for _ in chat_log.async_add_delta_content_stream(
            self.entity_id, _reply()
        ):
            pass

    def _refusal_line(
        self, pending_actions: Mapping[str, dict[str, Any]], pin_reply: PinReply
    ) -> str | None:
        """
        Return the fixed line for a request another prompt refused, if any.

        Said in fixed words, not only the model's (#974), and naming the
        request a PIN said next would confirm, so it is not spent on an action
        its speaker never heard named (#1001). That is read when the line is
        built, not when the request was refused: the prompt that refused it
        may be gone by then, or replaced. For another voice's prompt, the one
        a PIN would follow (`newest_pin_prompt`) is named; failing that, the
        one that refused it if it can still be answered; with neither, the
        user is asked to make the request again. A prompt whose PIN reply
        another turn is handling is named as in progress, not as waiting for
        a PIN (#1004). Nothing is said once this turn's PIN ran an action, or
        about the prompt this turn is answering.
        """
        if not refusal_line_due(pending_actions, pin_reply):
            return None
        now = dt_util.utcnow()
        refusing = pending_actions.get(pin_reply.waiting_action_id or "")
        if refusing is not None and (
            pending_action_expired(refusing, now)
            or int(refusing.get("attempts", 0) or 0) >= MAX_PIN_ATTEMPTS
        ):
            refusing = None
        if pin_reply.other_voice_waiting:
            conversation_id = pin_reply.waiting_conversation
            followed = (
                newest_pin_prompt(pending_actions, conversation_id)
                if conversation_id
                else None
            )
            waiting, key = followed or refusing, "pin_other_voice_waiting_line"
            if followed is None and refusing and refusing.get("reply_turn"):
                key = "pin_in_progress_line"
        else:
            waiting, key = refusing, "pin_in_progress_line"
        if waiting is None:
            return pin_msg(self.hass, "pin_request_again_line")
        return pin_msg(
            self.hass, key, action=describe_pending_action(self.hass, waiting)
        )

    def _pin_lines(
        self, pending_actions: dict[str, dict[str, Any]], pin_reply: PinReply
    ) -> list[str]:
        """Return the fixed lines this turn's reply must carry, in order."""
        lines: list[str] = []
        if pin_reply.confirmed and pin_reply.outcome == PIN_OUTCOME_PARTIAL:
            # Said in fixed words: "PIN accepted: unlock..." alone would
            # read as done with one of the locks still locked (#948).
            lines.append(
                pin_msg(
                    self.hass,
                    "pin_partial_line",
                    action=pin_reply.confirmed,
                    failed=describe_failed_targets(
                        self.hass, pin_reply.failed_targets, pin_reply.failed_count
                    ),
                )
            )
        elif pin_reply.confirmed:
            key = {
                PIN_OUTCOME_FAILED: "pin_failed_line",
                PIN_OUTCOME_UNKNOWN: "pin_unknown_line",
            }.get(pin_reply.outcome, "pin_done_line")
            lines.append(pin_msg(self.hass, key, action=pin_reply.confirmed))
        elif pin_reply.spent:
            # A PIN from this message failed the check. Said in fixed words,
            # because a model that then loops on the refusals leaves no reply
            # of its own (the round-limit guard adds none when a PIN line
            # follows), and "What is your PIN?" alone would have the user
            # repeat the wrong one (red team, 2026-10-16). `pin_lines_follow`
            # (helpers.py) mirrors these cases.
            lines.append(pin_msg(self.hass, "pin_incorrect_line"))
            if not prompts_awaiting_reply(pending_actions, pin_reply):
                # The prompt took its last reply, or the request its last
                # attempt: no question follows, so say what comes next.
                lines.append(pin_msg(self.hass, "pin_request_again_line"))
        if (
            refusal := self._refusal_line(pending_actions, pin_reply)
        ) and refusal not in lines:
            lines.append(refusal)
        lines.extend(
            pin_msg(
                self.hass,
                "pin_confirm_line",
                action=describe_pending_action(self.hass, action),
            )
            for action in prompts_awaiting_reply(pending_actions, pin_reply)
        )
        return lines

    async def _async_add_pin_lines(
        self,
        chat_log: conversation.ChatLog,
        pending_actions: dict[str, dict[str, Any]],
        pin_reply: PinReply,
        *,
        streamed: bool,
    ) -> None:
        """
        Say which action the PIN ran or will confirm, in fixed words.

        The model's reply names the action in its own words, which can be
        wrong: in a field test it asked for the PIN "to lock the door" while
        the held call unlocked it. These lines are built from the action
        itself and go in front of the reply, so the turn's result shows them
        and the reply still ends with the model's question, which is what
        keeps a satellite listening for the PIN (ChatLog.continue_conversation
        reads the last character). A refusal for another prompt (another
        voice's, or one another turn is still handling) with no prompt of this
        turn's goes after the reply instead, so the reply ends on it and the
        satellite stops listening (#1001). They are also
        spoken when a pipeline is listening for deltas: only the lines when
        the reply was streamed, the joined reply when it was not (schema-first
        mode), since a pipeline past HA's streaming threshold speaks deltas
        alone.

        Once delivered, the prompts are marked disclosed: only then can the
        user's next message answer them (`start_pin_turn`).
        """
        lines = self._pin_lines(pending_actions, pin_reply)
        if not lines:
            return
        text = " ".join(lines)
        reply = chat_log.content[-1] if chat_log.content else None
        if not (
            isinstance(reply, conversation.AssistantContent)
            and not reply.tool_calls
            and reply.content
        ):
            # The lines are the whole reply: end with a question when a prompt
            # waits, so a satellite keeps listening for the PIN.
            if prompts_awaiting_reply(pending_actions, pin_reply):
                text = f"{text} {pin_msg(self.hass, 'pin_ask_line')}"
            await self._async_add_spoken_reply(chat_log, text)
            disclose_pin_prompts(pending_actions, pin_reply)
            return
        if pin_reply.refused_for_a_prompt and not prompts_awaiting_reply(
            pending_actions, pin_reply
        ):
            # A refusal with nothing to answer goes after the model's reply,
            # so the reply ends on it rather than on a question of the
            # model's: a satellite would keep listening, and the PIN said
            # next would go to the prompt that refused it (#1001).
            merged = f"{reply.content}\n\n{text}"
        else:
            merged = f"{text}\n\n{reply.content}"
        if prompts_awaiting_reply(pending_actions, pin_reply) and not str(
            reply.content
        ).rstrip().endswith(_CONTINUE_MARKS):
            # The model asked without a question mark ("Please enter the
            # PIN."), which closes a satellite's microphone: HA keeps
            # listening only when the reply ends with one (field test
            # 2026-10-15). Ask in fixed words, spoken and shown.
            ask = pin_msg(self.hass, "pin_ask_line")
            text = f"{text} {ask}"
            merged = f"{merged} {ask}"
        if getattr(chat_log, "delta_listener", None) is not None:
            count = len(chat_log.content)
            await self._async_stream_text(chat_log, text if streamed else merged)
            if len(chat_log.content) == count + 1 and chat_log.content[-2] is reply:
                # The spoken copy is folded into the reply below.
                del chat_log.content[-1]
        if chat_log.content and chat_log.content[-1] is reply:
            # One replacement, so a chat_log subscriber sees the reply once.
            del chat_log.content[-1]
            chat_log.async_add_assistant_content_without_tools(
                dataclasses.replace(reply, content=merged)
            )
        disclose_pin_prompts(pending_actions, pin_reply)

    async def _async_speak_turn_start_ack(
        self, chat_log: conversation.ChatLog, ack: VoiceAck
    ) -> int | None:
        """
        Speak a turn-start acknowledgement now; return its chat_log index.

        Called before tool indexing and model setup, so it covers those as
        well as the model's prefill (#671). None when there was none or it was
        not committed.
        """
        if not ack.text or ack.timing != VOICE_ACK_TIMING_TURN_START:
            return None
        index = len(chat_log.content)
        await self._async_add_spoken_reply(chat_log, _padded_for_streaming(ack.text))
        committed = len(chat_log.content) == index + 1 and isinstance(
            chat_log.content[index], conversation.AssistantContent
        )
        return index if committed else None

    async def _async_ensure_reply_after_ack(
        self,
        chat_log: conversation.ChatLog,
        ack_index: int | None,
        stream_error: Exception | None,
    ) -> None:
        """
        Add the failure reply when a turn-start acknowledgement is all there is.

        The caller's no-reply guard reads the last entry, which a lone
        acknowledgement would satisfy; recovery covers the usual paths, this
        covers recovery being skipped (graph state unavailable).
        """
        if ack_index is None or _reply_entry(chat_log.content, ack_index) is not None:
            return
        await self._async_add_spoken_reply(
            chat_log, _streaming_failure_content(stream_error)
        )

    async def _async_answer_bare_decline(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        thread_id: str,
    ) -> conversation.ConversationResult | None:
        """
        Answer a spoken "No" to the agent's closing question with a fixed line.

        A reply ending in a question reopens a satellite's microphone, and a
        bare decline then cost a model call, and a spoken acknowledgement
        before it, to hear "OK" (#954). Answered here is only a satellite
        turn whose whole text declines, when the last thing the conversation
        heard was this agent asking whether there is more to do, and the
        speaker's thread ends with that question too: another voice's or
        another agent's question is not this speaker's to close, and a fixed
        line added after the model's reply is in the chat log only. A PIN
        prompt asks too, and its answer is never taken from here: any held
        action on the thread or conversation leaves the turn to the model.
        The exchange is saved to the thread, so the next turn reads the
        question as answered. Returns None for a turn left to the model,
        which includes any failure to read or save the thread.
        """
        language = user_input.language
        reply = (
            _decline_reply(user_input.text, language)
            if user_input.satellite_id
            else None
        )
        runtime_data = self.entry.runtime_data
        if (
            reply is None
            or not _asks_if_there_is_more(
                _reply_before_this_turn(chat_log, self.entity_id), language
            )
            or any(
                thread_id in (action.get("thread_id"), action.get("voice_thread"))
                or chat_log.conversation_id
                in (action.get("thread_id"), action.get("voice_conversation"))
                for action in runtime_data.pending_actions.values()
            )
        ):
            return None
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        try:
            app = workflow.compile(
                store=runtime_data.store, checkpointer=runtime_data.checkpointer
            )
            state = await app.aget_state(config)
            history = state.values.get("messages") or []
            # `next` is set when the turn before was cut short: its trimming
            # is still owed, and writing as the last node would skip it.
            if (
                state.next
                or not history
                or not _asks_if_there_is_more(_message_text(history[-1]), language)
            ):
                return None
            await app.aupdate_state(
                config,
                {
                    "messages": [
                        HumanMessage(content=user_input.text, id=ulid.ulid_now()),
                        AIMessage(content=reply, id=ulid.ulid_now()),
                    ]
                },
                # The graph's last node: the thread is left as a finished
                # turn leaves it, with nothing waiting to run.
                as_node="summarize_and_remove_messages",
            )
        except Exception:
            _LOGGER.debug("Bare decline left to the model", exc_info=True)
            return None
        await self._async_add_spoken_reply(chat_log, reply)
        return conversation.async_get_result_from_chat_log(user_input, chat_log)

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Process the user input."""
        request_at = dt_util.utcnow()
        runtime_data = self.entry.runtime_data
        intent_response = intent.IntentResponse(language=user_input.language)

        llm_context = llm.LLMContext(
            platform=DOMAIN,
            context=user_input.context,
            language=user_input.language,
            assistant=conversation.DOMAIN,
            device_id=user_input.device_id,
        )

        message_history = self._async_get_message_history(chat_log)

        conversation_id = (
            ulid.ulid_now()
            if chat_log.conversation_id is None
            else chat_log.conversation_id
        )

        deployment = runtime_data.model_deployments.get("chat", "edge")
        # The turn's PIN id is chosen here so the turn's end can drop the
        # prompts it leaves unanswerable however it returns or fails: a
        # stored prompt is then a live one (end_pin_turn, #974).
        pin_turn_id = ulid.ulid_now()
        try:
            # A provider this turn cannot connect to is tried once, not once
            # per model call (#1027).
            async with local_chat_session(deployment, category="chat"):
                with skipping_unreachable_providers(), runtime_data.turn_active():
                    return await self._async_handle_message_active(
                        user_input,
                        chat_log,
                        intent_response,
                        llm_context,
                        message_history,
                        conversation_id,
                        pin_turn_id=pin_turn_id,
                        request_at=request_at,
                    )
        finally:
            end_pin_turn(runtime_data.pending_actions, pin_turn_id)

    async def _async_handle_message_active(  # noqa: PLR0911, PLR0913
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        intent_response: intent.IntentResponse,
        llm_context: llm.LLMContext,
        message_history: list[Any],
        conversation_id: str,
        *,
        pin_turn_id: str,
        request_at: datetime,
    ) -> conversation.ConversationResult:
        """Process user input while local chat activity is already marked."""
        hass = self.hass
        runtime_data = self.entry.runtime_data
        options = runtime_data.options

        # Silently drop phantom STT transcriptions of silence/background noise.
        if _is_stt_hallucination(
            user_input.text,
            _get_stt_hallucination_patterns(options),
            _get_stt_hallucination_exact_patterns(options),
        ):
            _LOGGER.debug("Ignoring hallucinated STT input: %s", user_input.text)
            return conversation.ConversationResult(
                response=intent_response, conversation_id=conversation_id
            )

        speaker = await self._async_speaker(
            llm_context.device_id, request_at=request_at
        )
        thread_id, waiting_prompt = await self._async_turn_thread(
            conversation_id, speaker, user_input.text
        )
        # A chat_log is shared by the room, so another agent's turn cannot be
        # attributed to a voice and stays out of every voice's history.
        message_history = [] if speaker else message_history

        # A PIN confirmation is accepted only from this message, and a PIN
        # prompt waiting on this thread is answered by it or not at all,
        # so this runs before any other early return. A turn that fails keeps
        # the prompt for the user's next message (keep_pin_prompts).
        pin_reply = start_pin_turn(
            runtime_data.pending_actions, thread_id, user_input.text, pin_turn_id
        )

        if not message_history and (
            declined := await self._async_answer_bare_decline(
                user_input, chat_log, thread_id
            )
        ):
            return declined

        # Multi-API initialization
        try:
            llm_api = await self._async_init_llm_apis(llm_context)
        except HomeAssistantError as err:
            keep_pin_prompts(runtime_data.pending_actions, pin_reply)
            intent_response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                str(err),
            )
            return conversation.ConversationResult(
                response=intent_response, conversation_id=conversation_id
            )

        if not options.get(CONF_SCHEMA_FIRST_YAML, False) and _is_dashboard_request(
            user_input.text
        ):
            intent_response.async_set_speech(
                "Please enable 'Schema-first JSON for YAML requests' in "
                "HGA's configuration and try again"
            )
            return conversation.ConversationResult(
                response=intent_response, conversation_id=conversation_id
            )

        # Use the already-configured chat model from __init__.py. Checked before the
        # acknowledgement: once a pipeline streams that, it never speaks an error.
        base_llm = runtime_data.chat_model
        if not runtime_data.chat_has_provider or not hasattr(base_llm, "bind_tools"):
            _LOGGER.error("Error during conversation processing.")
            intent_response = intent.IntentResponse(language=user_input.language)
            intent_response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                _no_chat_model_message(
                    self.entry, has_provider=runtime_data.chat_has_provider
                ),
            )
            return conversation.ConversationResult(
                response=intent_response, conversation_id=conversation_id
            )

        # The schema-first path adds its whole reply at once, which a pipeline
        # already streaming (started by the acknowledgement) would never speak.
        ack = _voice_tool_acknowledgement(options, user_input)
        ack_index = (
            None
            if options.get(CONF_SCHEMA_FIRST_YAML, False)
            else await self._async_speak_turn_start_ack(chat_log, ack)
        )

        # --- Global Tool Indexing ---
        # Passing llm_api enables the per-turn top-up: live tools missing from
        # the index (device-gated Assist tools) are indexed inline before
        # retrieval runs for this turn. Runs after the dashboard/noise early
        # returns so phantom STT turns never pay for index writes.
        await self._async_index_tools(llm_context, runtime_data, llm_api)

        tools, langchain_tools = self._async_get_all_tools(llm_api.apis)

        # Resolve user name (None means automation)
        user_name = None
        # A voice satellite or an automation carries no user: not an admin.
        requester_is_admin = False
        if (
            user_input.context
            and user_input.context.user_id
            and (user := await hass.auth.async_get_user(user_input.context.user_id))
        ):
            user_name = user.name
            requester_is_admin = bool(user.is_admin)

        prompt, volatile_prompt = self._async_render_system_prompt(
            llm_context, user_name, llm_api, has_tools=bool(tools)
        )
        volatile_prompt = "\n".join(
            filter(
                None,
                [
                    volatile_prompt,
                    self._speaker_prompt(speaker),
                    _voice_turn_prompt(user_input),
                ],
            )
        )

        app_config: RunnableConfig = {
            "configurable": {
                **self._turn_identity(
                    conversation_id=conversation_id,
                    speaker=speaker,
                    thread_id=thread_id,
                    waiting_prompt=waiting_prompt,
                    user_name=user_name,
                ),
                "pin_reply": pin_reply,
                "requester_is_admin": requester_is_admin,
                "chat_model": base_llm,
                "chat_model_options": runtime_data.chat_model_options,
                "prompt": prompt,
                "prompt_volatile": volatile_prompt,
                "options": options,
                "vlm_model": runtime_data.vision_model,
                "summarization_model": runtime_data.summarization_model,
                "langchain_tools": langchain_tools,
                "ha_llm_api": llm_api or None,
                "hass": hass,
                "pending_actions": runtime_data.pending_actions,
                "hga_runtime_data": runtime_data,
                "tool_index_ready": runtime_data.tool_index_ready,
                "tool_indexing_in_progress": runtime_data.tool_indexing_in_progress,
                "tool_index_failed": runtime_data.tool_index_failed,
            },
            "recursion_limit": 20,
        }

        # Compile graph into a LangChain Runnable.
        app = workflow.compile(
            store=self.entry.runtime_data.store,
            checkpointer=self.entry.runtime_data.checkpointer,
            debug=LANGCHAIN_LOGGING_LEVEL == "debug",
        )

        # Agent input: message history + current user request. The request
        # carries an explicit id so the non-streaming path can find it in the
        # returned thread (add_messages keeps a caller-supplied id).
        messages = [
            *message_history,
            HumanMessage(content=user_input.text, id=ulid.ulid_now()),
        ]
        app_input = _turn_input(messages)

        # Interact with agent app.
        if options.get(CONF_SCHEMA_FIRST_YAML, False):
            try:
                await self._async_run_ainvoke(
                    app, app_input, app_config, chat_log, tools
                )
            except HomeAssistantError as err:
                keep_pin_prompts(runtime_data.pending_actions, pin_reply)
                # The error is the whole reply, so it says why a request was
                # not held (#1001). No prompt was delivered, so it promises
                # nothing for the PIN; end_pin_turn drops what this turn made.
                refusal = self._refusal_line(runtime_data.pending_actions, pin_reply)
                intent_response.async_set_error(
                    intent.IntentResponseErrorCode.UNKNOWN,
                    f"{refusal} {err}" if refusal else str(err),
                )
                return conversation.ConversationResult(
                    response=intent_response, conversation_id=conversation_id
                )
        elif await self._async_run_astream(
            app,
            app_input,
            app_config,
            chat_log,
            tools,
            ack,
            ack_index,
            pin_lines_pending=lambda: bool(
                self._pin_lines(runtime_data.pending_actions, pin_reply)
            ),
        ):
            # The stream failed: the user's reply may never have been answered.
            keep_pin_prompts(runtime_data.pending_actions, pin_reply)

        await self._async_finish_reply(
            chat_log,
            runtime_data.pending_actions,
            pin_reply,
            streamed=not options.get(CONF_SCHEMA_FIRST_YAML, False),
        )
        return conversation.async_get_result_from_chat_log(user_input, chat_log)

    async def _async_finish_reply(
        self,
        chat_log: conversation.ChatLog,
        pending_actions: dict[str, dict[str, Any]],
        pin_reply: PinReply,
        *,
        streamed: bool,
    ) -> None:
        """End the turn's reply: never empty, and naming any PIN action."""
        # Guard against a turn that committed no reply (e.g. a HomeAssistantError
        # swallowed mid-stream and a state recovery that raised too). Earlier
        # turns' replies do not count: async_get_result_from_chat_log reads the
        # LAST entry, and HA drops the whole turn from chat_log unless we leave
        # our mark on it (see _async_get_message_history). A PIN line is a
        # reply of its own, and "try again" would be wrong next to "PIN
        # accepted".
        last = chat_log.content[-1] if chat_log.content else None
        # An entry with no text and no tool call says nothing either (#946).
        no_reply = not isinstance(last, conversation.AssistantContent) or not (
            (last.content and last.content.strip()) or last.tool_calls
        )
        if no_reply and not self._pin_lines(pending_actions, pin_reply):
            # Nothing to say at all: a turn ended on a tool round whose PIN
            # prompt vanished before the reply (the store evicted it, or a
            # concurrent turn dropped it), or recovery found nothing.
            _LOGGER.warning("Turn ended with no reply; apologizing.")
            await self._async_add_spoken_reply(chat_log, NO_REPLY_APOLOGY)
        await self._async_add_pin_lines(
            chat_log, pending_actions, pin_reply, streamed=streamed
        )

    async def _async_discover_provider_tools(  # noqa: PLR0913
        self,
        llm_context: llm.LLMContext,
        runtime_data: HGAData,
        all_available_api_ids: list[str],
        index_tasks: list[Any],
        new_hashes: dict[str, str],
        seen_keys: set[str],
        discovered_api_ids: set[str],
    ) -> None:
        """Discover and prepare provider tools for indexing."""
        for api_id in all_available_api_ids:
            try:
                # Isolate each provider discovery
                api_instance = await llm.async_get_api(self.hass, api_id, llm_context)
                self._queue_api_instance_tools(
                    api_id,
                    api_instance,
                    runtime_data,
                    index_tasks,
                    new_hashes,
                    seen_keys,
                )
            except Exception as err:  # noqa: BLE001
                _LOGGER.warning("Failed to index tool provider %s: %s", api_id, err)
                continue
            # Only an api that enumerated cleanly may have its rows evicted: a
            # discovery that raised knows nothing about which tools still exist.
            discovered_api_ids.add(api_id)

    def _queue_api_instance_tools(  # noqa: PLR0913
        self,
        api_id: str,
        api_instance: llm.APIInstance,
        runtime_data: HGAData,
        index_tasks: list[Any],
        new_hashes: dict[str, str],
        seen_keys: set[str] | None = None,
        remote_judged: frozenset[str] | None = None,
    ) -> None:
        """
        Queue index writes for an API instance's new or changed tools.

        A remote Home Assistant's tools are indexed with the words of its
        server's name that say which house it is, so a request naming that
        house ranks its tools above this one's namesakes (#848). The words
        indexed are kept per API, so a renamed server is indexed again.
        `remote_judged`: the remote APIs as judged this turn, if known.

        Failures are isolated per tool: one unserializable schema must not
        starve every later tool of its API (which would reproduce the very
        missing-tool bug the top-up exists to fix, and re-fire the top-up
        every turn for the healthy neighbors too).
        """
        api_name = remote_house_name(api_id, api_instance, remote_judged)
        house = remote_house_words(api_name) if api_name is not None else ""
        runtime_data.tool_index_houses[api_id] = house
        label = f" (at {house})" if house else ""
        for tool in api_instance.tools:
            # Recorded before the schema conversion below, which can raise: a
            # tool whose schema fails to serialize is still LIVE, and the
            # eviction sweep must not read its absence here as "gone".
            if seen_keys is not None:
                seen_keys.add(tool_index_key(api_id, tool.name))
            try:
                # Composite hash: api_id + name + description + schema
                schema_json = json.dumps(
                    safe_convert(
                        tool.parameters,
                        custom_serializer=api_instance.custom_serializer,
                    ),
                    sort_keys=True,
                )
                is_actuation = is_actuation_tool(tool.name)
                raw_content = (
                    f"provider:{api_id}\nname:{tool.name}\n"
                    f"description:{tool.description}\nparameters:{schema_json}\n"
                    f"actuation:{is_actuation}\nhouse:{house}"
                )
                content_hash = hashlib.sha256(raw_content.encode()).hexdigest()

                tool_key = tool_index_key(api_id, tool.name)
                if runtime_data.tool_content_hashes.get(tool_key) != content_hash:
                    # Prep for embedding
                    embedding_text = strip_for_embedding(
                        f"{tool.name}{label}: {tool.description}"
                    )
                    index_tasks.append(
                        runtime_data.store.aput(
                            ("system", "tools"),
                            key=tool_key,
                            value={
                                "content": truncate_for_embedding_index(embedding_text),
                                "name": tool.name,
                                "api_id": api_id,
                                "description": tool.description,
                                "parameters": schema_json,
                                "is_actuation": is_actuation,
                            },
                        )
                    )
                    new_hashes[tool_key] = content_hash
            except Exception as err:  # noqa: BLE001
                _LOGGER.warning(
                    "Failed to queue tool %s of API %s for indexing: %s",
                    _format_tool_keys_for_log({str(getattr(tool, "name", "?"))}),
                    api_id,
                    err,
                )

    async def _async_discover_local_tools(
        self,
        runtime_data: HGAData,
        index_tasks: list[Any],
        new_hashes: dict[str, str],
        seen_keys: set[str],
    ) -> None:
        """Discover and prepare local tools for indexing."""
        local_tools = {
            "get_and_analyze_camera_image": get_and_analyze_camera_image,
            "get_camera_last_events": get_camera_last_events,
            "get_camera_history": get_camera_history,
            "upsert_memory": upsert_memory,
            "list_memories": list_memories,
            "forget_memory": forget_memory,
            "get_entity_history": get_entity_history,
            "confirm_sensitive_action": confirm_sensitive_action,
            "alarm_control": alarm_control,
            "resolve_entity_ids": resolve_entity_ids,
            "write_yaml_file": write_yaml_file,
        }
        # Mirror the dispatch-time guard: add_automation is excluded when
        # schema_first_yaml=True so the index and langchain_tools stay in sync.
        if not self.entry.options.get(CONF_SCHEMA_FIRST_YAML, False):
            local_tools["add_automation"] = add_automation
        if self._network_audit_available():
            local_tools["audit_home_security"] = audit_home_security
        for t_name, t_func in local_tools.items():
            # Recorded up front for the same reason as the provider loop: a
            # tool that fails to serialize is still live, not evictable.
            seen_keys.add(tool_index_key("hga_local", t_name))
            try:
                # tool_call_schema excludes InjectedToolArg / InjectedStore.
                params = langchain_tool_parameters_json(t_func)

                is_actuation = is_actuation_tool(t_name)
                # LangChain tools have .name, .description,
                # and .args_schema (or similar)
                # We'll use a simplified schema extraction for indexing
                raw_content = (
                    f"provider:hga_local\nname:{t_name}\n"
                    f"description:{t_func.description}\nparameters:{params}\n"
                    f"actuation:{is_actuation}"
                )
                content_hash = hashlib.sha256(raw_content.encode()).hexdigest()
                tool_key = tool_index_key("hga_local", t_name)
                if runtime_data.tool_content_hashes.get(tool_key) != content_hash:
                    embedding_text = strip_for_embedding(
                        f"{t_name}: {t_func.description}"
                    )

                    index_tasks.append(
                        runtime_data.store.aput(
                            ("system", "tools"),
                            key=tool_key,
                            value={
                                "content": truncate_for_embedding_index(embedding_text),
                                "name": t_name,
                                "api_id": "hga_local",
                                "description": t_func.description,
                                "parameters": params,
                                "is_actuation": is_actuation,
                            },
                        )
                    )
                    new_hashes[tool_key] = content_hash
            except Exception as err:  # noqa: BLE001
                _LOGGER.warning("Failed to index local tool %s: %s", t_name, err)

    @staticmethod
    def _renamed_houses(llm_api: MultiLLMAPI, runtime_data: HGAData) -> set[str]:
        """Return the indexed APIs whose house words changed since indexing."""
        indexed = runtime_data.tool_index_houses
        renamed: set[str] = set()
        for api_id, instance in llm_api.apis.items():
            if api_id not in indexed:
                continue
            api_name = remote_house_name(
                api_id, instance, llm_api.remote_home_assistants
            )
            house = remote_house_words(api_name) if api_name is not None else ""
            if indexed[api_id] != house:
                renamed.add(api_id)
        return renamed

    async def _async_index_tools(  # noqa: PLR0912, PLR0915
        self,
        llm_context: llm.LLMContext,
        runtime_data: HGAData,
        llm_api: MultiLLMAPI | None = None,
    ) -> None:
        """
        Discover and index tools in the vector store.

        Called at startup (async_added_to_hass) so the index is ready before the
        first user query. Also called per-turn with the loaded ``llm_api``: once
        the index is ready, a set comparison of live tool keys against the cached
        hashes detects tools that exist this turn but were never indexed —
        device-gated Assist tools (e.g. the timer intents, exposed only when a
        timer-capable satellite is the requester) can never appear in the
        device-less startup pass. Any missing key triggers a top-up sourced from
        the already-loaded API instances. The turn waits for it briefly, so the
        new tools are normally retrievable on the triggering turn.
        """
        if (
            runtime_data.tool_indexing_in_progress
            or runtime_data.tool_index_failed
            or (
                not runtime_data.tool_index_ready
                and monotonic() < runtime_data.tool_index_retry_after
            )
        ):
            _LOGGER.debug(
                "Tool index guard skipped indexing: ready=%s indexing=%s "
                "failed=%s cached_hashes=%d.",
                runtime_data.tool_index_ready,
                runtime_data.tool_indexing_in_progress,
                runtime_data.tool_index_failed,
                len(runtime_data.tool_content_hashes),
            )
            return
        inline_delta = False
        missing_keys: set[str] = set()
        if runtime_data.tool_index_ready:
            if llm_api is None:
                return
            live_keys = {
                tool_index_key(api_id, tool.name)
                for api_id, api in llm_api.apis.items()
                for tool in api.tools
            }
            missing_keys = live_keys - runtime_data.tool_content_hashes.keys()
            # A remote server renamed, or newly judged remote or not, since
            # its tools were indexed: index them again under its house (#848).
            missing_keys |= {
                tool_index_key(api_id, tool.name)
                for api_id in self._renamed_houses(llm_api, runtime_data)
                for tool in llm_api.apis[api_id].tools
            }
            if not missing_keys:
                return
            if runtime_data.pool is not None and runtime_data.pool.closed:
                # The turn outlived its entry. Before the "indexing" signal: the
                # reloaded entry's sensor would get it, and nothing after it.
                _LOGGER.debug("Tool index top-up skipped: the entry unloaded.")
                return
            inline_delta = True
            _LOGGER.info(
                "Tool index top-up: %d live tool(s) not in index: %s.",
                len(missing_keys),
                _format_tool_keys_for_log(missing_keys),
            )
        runtime_data.tool_indexing_in_progress = True
        async_dispatcher_send(self.hass, SIGNAL_TOOL_INDEX_UPDATED, "indexing", 0)

        index_tasks: list[Any] = []
        new_hashes: dict[str, str] = {}
        seen_keys: set[str] = set()
        discovered_api_ids: set[str] = set()
        handed_off = False
        try:
            if inline_delta and llm_api is not None:
                # Source definitions from the APIs already loaded for this turn:
                # the tools are in hand, so no second llm.async_get_api round
                # trip (whose failure would leave the key unindexed and re-fire
                # discovery every turn). Local tools cannot be missing here —
                # they are not device-gated and were indexed at startup.
                for api_id, api_instance in llm_api.apis.items():
                    try:
                        self._queue_api_instance_tools(
                            api_id,
                            api_instance,
                            runtime_data,
                            index_tasks,
                            new_hashes,
                            remote_judged=llm_api.remote_home_assistants,
                        )
                    except Exception as err:  # noqa: BLE001
                        _LOGGER.warning(
                            "Failed to queue tools of loaded API %s: %s", api_id, err
                        )
            else:
                # An admin-only API loads only for an admin's turn (#918), and
                # this pass may have no user at all. Its tools are indexed by
                # the top-up of a turn that loaded it; counting it as
                # discovered here drops its rows, so a tool it no longer has
                # does not stay in the index. An admin's next turn puts the
                # live ones back, as a satellite's does for the timer tools.
                registered_apis = llm.async_get_apis(self.hass)
                all_available_api_ids = [
                    api.id for api in registered_apis if not llm_api_requires_admin(api)
                ]
                discovered_api_ids.update(
                    api.id for api in registered_apis if llm_api_requires_admin(api)
                )
                # A full pass run by an admin's turn has the API in hand:
                # its tools are indexed in this pass, so their rows are kept
                # and the next turn needs no top-up.
                if llm_api is not None:
                    for api_id, api_instance in llm_api.apis.items():
                        if api_id not in discovered_api_ids:
                            continue
                        try:
                            self._queue_api_instance_tools(
                                api_id,
                                api_instance,
                                runtime_data,
                                index_tasks,
                                new_hashes,
                                seen_keys,
                                remote_judged=llm_api.remote_home_assistants,
                            )
                        except Exception as err:  # noqa: BLE001
                            _LOGGER.warning(
                                "Failed to queue tools of loaded API %s: %s",
                                api_id,
                                err,
                            )
                            # Its tools were not all read, so the rows of the
                            # ones missed must not be dropped.
                            discovered_api_ids.discard(api_id)
                # 1. Index Providers
                await self._async_discover_provider_tools(
                    llm_context,
                    runtime_data,
                    all_available_api_ids,
                    index_tasks,
                    new_hashes,
                    seen_keys,
                    discovered_api_ids,
                )
                # 2. Index Local LangChain Tools (provider: hga_local)
                await self._async_discover_local_tools(
                    runtime_data, index_tasks, new_hashes, seen_keys
                )
                discovered_api_ids.add("hga_local")
                # 3. Drop rows for tools that no longer exist.
                await self._async_evict_stale_tool_index_rows(
                    runtime_data, seen_keys, discovered_api_ids
                )

            if index_tasks:
                _LOGGER.info(
                    "Tool index starting: %d tool(s) queued for indexing/update.",
                    len(new_hashes),
                )
                if inline_delta:
                    # A task of its own, so neither the end of the wait nor a
                    # cancelled turn stops it (#1289). The entry unload and an
                    # embedder switch cancel it through tool_index_task.
                    turn_waiting = asyncio.Event()
                    turn_waiting.set()
                    delta_task = self.hass.async_create_background_task(
                        self._async_write_tool_index_delta(
                            runtime_data, index_tasks, new_hashes, turn_waiting
                        ),
                        name="hga_tool_index_top_up",
                    )
                    runtime_data.tool_index_task = delta_task
                    handed_off = True
                    try:
                        await self._async_wait_for_tool_index_delta(delta_task)
                    finally:
                        turn_waiting.clear()
                elif runtime_data.pool is not None and runtime_data.pool.closed:
                    # The entry unloaded while this turn was in discovery:
                    # the write would only die on the closed pool.
                    _LOGGER.debug("Tool index write skipped: the entry unloaded.")
                    runtime_data.tool_indexing_in_progress = False
                else:
                    # A background task: HA's bootstrap waits on ordinary
                    # tasks, so a slow index build (embeddings over the
                    # network) held up startup until its timeout (#811). The
                    # entry unload cancels it through tool_index_task.
                    runtime_data.tool_index_task = (
                        self.hass.async_create_background_task(
                            _run_tool_index_background(
                                index_tasks=index_tasks,
                                tool_hashes=new_hashes,
                                rd=runtime_data,
                                hass=self.hass,
                            ),
                            name="hga_tool_index",
                        )
                    )
                    handed_off = True
            elif inline_delta:
                # The missing live keys produced no writes (e.g. a tool whose
                # schema fails to serialize). The index stays valid but
                # incomplete; the next turn recomputes the same keys and
                # retries, so warn rather than claim success.
                _LOGGER.warning(
                    "Tool index top-up queued no writes; still missing: %s.",
                    _format_tool_keys_for_log(missing_keys),
                )
                async_dispatcher_send(
                    self.hass,
                    SIGNAL_TOOL_INDEX_UPDATED,
                    "ready",
                    len(runtime_data.tool_content_hashes),
                )
            else:
                runtime_data.tool_index_ready = True
                _LOGGER.info(
                    "Tool index ready: no tool changes detected (%d cached hash(es)).",
                    len(runtime_data.tool_content_hashes),
                )
                async_dispatcher_send(
                    self.hass,
                    SIGNAL_TOOL_INDEX_UPDATED,
                    "ready",
                    len(runtime_data.tool_content_hashes),
                )
        finally:
            if not handed_off:
                # Reset here — not in the write helpers — so a cancelled turn
                # (assist pipelines are routinely cancelled mid-await) cannot
                # latch the in-progress guard and block all future indexing.
                runtime_data.tool_indexing_in_progress = False
                # An admission marked during this pass is spent with it (#857).
                runtime_data.tool_index_rearmed = False
                # Close never-awaited store.aput coroutines from interrupted
                # paths; close() on a consumed coroutine is a no-op.
                close_pending_coroutines(index_tasks)

    async def _async_evict_stale_tool_index_rows(
        self,
        runtime_data: HGAData,
        seen_keys: set[str],
        discovered_api_ids: set[str],
    ) -> None:
        """
        Delete index rows for tools that no longer exist.

        The indexer only ever ``aput()``s, so a renamed or removed tool leaves
        its row behind forever. Those rows were assumed inert — the bind-time
        live filter excludes them — but inert is not harmless: vector search
        ranks and truncates *before* that filter runs, so a dead row consumes a
        retrieval slot and then vanishes. HA 2026.9 renamed every built-in tool
        to ``<domain>__<Name>``, which left a complete shadow copy of the old
        index behind; the old rows embed almost identically to their live twins
        and score slightly *higher* (same text, one prefix shorter), so they
        swept the top of every search and the model was handed a near-empty
        tool list.

        Scoped to ``discovered_api_ids`` so an API that failed to enumerate
        never loses its tools, and run only on the full discovery pass — the
        per-turn delta sees one device's view of the world, not all of it.
        Device-gated tools (timer intents, exposed only to a timer-capable
        satellite) are absent from this device-less pass and are evicted here,
        then re-added by the next such device's top-up; that round trip already
        happens on every restart, so it costs nothing new.
        """
        try:
            existing: list[Any] = []
            offset = 0
            while True:
                page = await runtime_data.store.asearch(
                    ("system", "tools"),
                    limit=_TOOL_INDEX_PAGE_SIZE,
                    offset=offset,
                )
                existing.extend(page)
                if len(page) < _TOOL_INDEX_PAGE_SIZE:
                    break
                offset += _TOOL_INDEX_PAGE_SIZE
        except Exception as err:  # noqa: BLE001
            _LOGGER.warning(
                "Could not list the tool index to evict stale rows: %s", err
            )
            return

        stale = [
            item.key
            for item in existing
            if item.key not in seen_keys
            and str(item.value.get("api_id", "")) in discovered_api_ids
        ]
        if not stale:
            return

        evicted = 0
        for key in stale:
            try:
                await runtime_data.store.adelete(("system", "tools"), key)
            except Exception as err:  # noqa: BLE001
                _LOGGER.warning("Failed to evict stale tool index row %s: %s", key, err)
                continue
            runtime_data.tool_content_hashes.pop(key, None)
            evicted += 1
        _LOGGER.info(
            "Tool index eviction: removed %d stale row(s) of %d: %s.",
            evicted,
            len(stale),
            _format_tool_keys_for_log(set(stale)),
        )

    @staticmethod
    async def _async_wait_for_tool_index_delta(task: asyncio.Task[None]) -> None:
        """Wait a limited time for a top-up, without stopping it after that."""
        # asyncio.wait neither cancels the task nor raises what it ended in.
        _done, pending = await asyncio.wait([task], timeout=_TOOL_INDEX_DELTA_WAIT_S)
        if pending:
            _LOGGER.warning(
                "Tool index top-up not finished after %.0f s (the embedding model "
                "is slow or still loading); this request goes on without the "
                "tools not indexed yet, and the top-up continues in the background",
                _TOOL_INDEX_DELTA_WAIT_S,
            )

    async def _async_write_tool_index_delta(
        self,
        runtime_data: HGAData,
        index_tasks: list[Any],
        new_hashes: dict[str, str],
        turn_waiting: asyncio.Event,
    ) -> None:
        """
        Write a turn's index delta, recording the tools as they are written.

        Runs as a background task, which owns ``tool_indexing_in_progress``.
        Recording them along the way means a write that fails or is cancelled
        partway leaves only the rest for the next turn (#1289). Once
        ``turn_waiting`` is cleared, it writes only while no turn is running.

        Unlike the startup path, a failure here must not latch
        ``tool_index_failed``: the existing index is still valid and keeps
        serving retrieval (``tool_index_ready`` remains True) — only the rest
        of the delta is missing, and the next turn queues it again.
        """
        before = runtime_data.embedding_fingerprint
        keys = list(new_hashes)
        # Two tools of one name share a key; positions then do not line up, and
        # the hashes are recorded only once everything is written.
        aligned = len(keys) == len(index_tasks)

        def _build_changed() -> bool:
            # A build adopted during the write: these vectors are the old
            # build's, and a hash would keep the rebuild from replacing them.
            after = runtime_data.embedding_fingerprint
            return bool(before and after and builds_differ(before.digest, after.digest))

        def _record(written: int) -> None:
            if aligned and not _build_changed():
                runtime_data.tool_content_hashes.update(
                    {key: new_hashes[key] for key in keys[:written]}
                )

        try:
            written, size = 0, 1
            while written < len(index_tasks):
                if not turn_waiting.is_set():
                    await runtime_data.turns_idle.wait()
                started = monotonic()
                batch = index_tasks[written : written + size]
                await gather_store_puts_in_chunks(batch)
                written += len(batch)
                _record(written)
                fast = monotonic() - started <= _TOOL_INDEX_DELTA_FAST_S
                size = _TOOL_INDEX_DELTA_BATCH if fast else 1
            if _build_changed():
                async_dispatcher_send(self.hass, SIGNAL_TOOL_INDEX_UPDATED, "stale", 0)
                return
            runtime_data.tool_content_hashes.update(new_hashes)
            _LOGGER.info(
                "Tool index top-up complete: %d tool(s) indexed (%d total).",
                len(new_hashes),
                len(runtime_data.tool_content_hashes),
            )
            async_dispatcher_send(
                self.hass,
                SIGNAL_TOOL_INDEX_UPDATED,
                "ready",
                len(runtime_data.tool_content_hashes),
            )
        except Exception as err:
            if isinstance(err, EmbeddingsUnavailableError):
                # Down, held or timed out: the chain logged why (#969).
                _LOGGER.debug("Tool index top-up skipped; retrying next turn: %s", err)
            else:
                _LOGGER.exception("Tool index top-up write failed; retrying next turn")
            # Terminal sensor signal: retrieval still serves what is indexed,
            # so the state is "ready", not a stuck "indexing", unless a build
            # adopted during the write made that index stale.
            async_dispatcher_send(
                self.hass,
                SIGNAL_TOOL_INDEX_UPDATED,
                "ready" if runtime_data.tool_index_ready else "stale",
                len(runtime_data.tool_content_hashes),
            )
        finally:
            # The writes a failure or a cancel left unstarted.
            close_pending_coroutines(index_tasks)
            runtime_data.tool_indexing_in_progress = False
            # An admission marked during this write is spent with it (#857).
            runtime_data.tool_index_rearmed = False

    async def _async_entry_update_listener(
        self, hass: HomeAssistant, entry: ConfigEntry
    ) -> None:
        """Handle options update."""
        # Reload as we update device info + entity name + supported features.
        await hass.config_entries.async_reload(entry.entry_id)
