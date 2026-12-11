# ruff: noqa: S101
"""
Tests for the repair issues on a feature that runs a retired OpenAI model.

Setup saves the default model into each feature, so an install made before
#1108 still runs gpt-5 / gpt-5-nano after OpenAI shuts them down on
2026-12-11, and nothing says which feature to change (#1110).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast, get_args
from unittest.mock import patch

import pytest
from homeassistant.config_entries import ConfigEntryDisabler, ConfigSubentry
from homeassistant.helpers import issue_registry as ir
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import MockConfigEntry, async_fire_time_changed

import custom_components.home_generative_agent as hga_component
from custom_components.home_generative_agent.const import (
    CHAT_MODEL_OPENAI_SUPPORTED,
    CONF_FEATURE_MODEL_NAME,
    DOMAIN,
    MODEL_CATEGORY_SPECS,
    OPENAI_REALTIME_TTS_MODEL,
    RECOMMENDED_OPENAI_STT_MODEL,
    STT_MODEL_OPENAI_SUPPORTED,
    SUBENTRY_TYPE_STT_PROVIDER,
    SUBENTRY_TYPE_TTS_PROVIDER,
    SUMMARIZATION_MODEL_OPENAI_SUPPORTED,
    TTS_MODEL_OPENAI_SUPPORTED,
    VLM_OPENAI_SUPPORTED,
)
from custom_components.home_generative_agent.core import (
    retired_model_guard as guard_module,
)
from custom_components.home_generative_agent.core.retired_model_guard import (
    ISSUE_RETIRED_OPENAI_COMPATIBLE_MODEL,
    ISSUE_RETIRED_OPENAI_COMPATIBLE_MODEL_SHUT_DOWN,
    ISSUE_RETIRED_OPENAI_MODEL,
    ISSUE_RETIRED_OPENAI_MODEL_PROXY,
    ISSUE_RETIRED_OPENAI_MODEL_SHUT_DOWN,
    ISSUE_RETIRED_OPENAI_STT_MODEL,
    ISSUE_RETIRED_OPENAI_TTS_MODEL,
    ISSUE_RETIRED_OPENAI_TTS_MODEL_SHUT_DOWN,
    RETIRED_OPENAI_MODELS,
    RETIRED_OPENAI_STT_MODELS,
    RETIRED_OPENAI_TTS_MODELS,
    SavedInputs,
    async_clear_retired_model_issue,
    async_setup_retired_model_issue,
    async_sync_retired_model_issue,
    is_openai_api_url,
    issue_id,
    parse_issue_id,
    retired_compatible_uses,
    retired_model_uses,
    retired_proxy_uses,
    retired_tts_uses,
    retirement_for,
    saved_stt_models,
    saved_tts_models,
)
from custom_components.home_generative_agent.core.subentry_types import (
    FeatureConfig,
    ModelProviderConfig,
)

from .test_fallback_setup import _fallback_setup_data, _patch_setup_dependencies

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

ENTRY_ID = "entry-1"
NOW = "custom_components.home_generative_agent.core.retired_model_guard.dt_util.now"
GPT5 = dt.date(2026, 12, 11)
O4 = dt.date(2026, 10, 23)
GPT4O = dt.date(2027, 1, 14)
TTS = dt.date(2027, 1, 6)
STT = dt.date(2027, 2, 26)


def _name(key: str, day: dt.date, entry_id: str) -> str:
    """Name an issue by key, date and entry: its id adds a digest of its lines."""
    return f"{key}_{day:%Y%m%d}_{entry_id}"


def _warning(day: dt.date, entry_id: str = ENTRY_ID) -> str:
    return _name(ISSUE_RETIRED_OPENAI_MODEL, day, entry_id)


def _error(day: dt.date, entry_id: str = ENTRY_ID) -> str:
    return _name(ISSUE_RETIRED_OPENAI_MODEL_SHUT_DOWN, day, entry_id)


def _tts_warning(day: dt.date = TTS, entry_id: str = ENTRY_ID) -> str:
    return _name(ISSUE_RETIRED_OPENAI_TTS_MODEL, day, entry_id)


def _tts_error(day: dt.date = TTS, entry_id: str = ENTRY_ID) -> str:
    return _name(ISSUE_RETIRED_OPENAI_TTS_MODEL_SHUT_DOWN, day, entry_id)


ALL_IDS = [
    _warning(GPT5),
    _error(GPT5),
    _warning(O4),
    _error(O4),
    _warning(GPT4O),
    _error(GPT4O),
    _tts_warning(),
    _tts_error(),
]
TTS_ON_OPENAI = [("TTS - OpenAI", "gpt-4o-mini-tts")]


def _reader(
    features: dict[str, FeatureConfig],
) -> Callable[[ConfigEntry], SavedInputs]:
    """Read fixed features with the entry's real TTS subentries."""
    return lambda e: SavedInputs(features, PROVIDERS, saved_tts_models(e))


def _provider(
    entry_id: str,
    provider_type: str,
    base_url: str | None = None,
    capabilities: frozenset[str] = frozenset({"chat", "vlm", "summarization"}),
) -> ModelProviderConfig:
    return ModelProviderConfig(
        entry_id=entry_id,
        name=entry_id,
        provider_type=cast("Any", provider_type),
        capabilities=set(capabilities),
        data={"settings": {"base_url": base_url} if base_url else {}},
    )


PROVIDERS = {
    "openai1": _provider("openai1", "openai"),
    "compat1": _provider("compat1", "openai_compatible", "http://llama.lan:8080/v1"),
    "ollama1": _provider("ollama1", "ollama"),
}


def _feature(feature_type: str, provider_id: str, model: str | None) -> FeatureConfig:
    return FeatureConfig(
        entry_id=f"{feature_type}-{provider_id}",
        name=feature_type,
        feature_type=feature_type,
        model_provider_id=provider_id,
        model={CONF_FEATURE_MODEL_NAME: model} if model else {},
        config={},
    )


def _features(*features: FeatureConfig) -> dict[str, FeatureConfig]:
    return {f.entry_id: f for f in features}


GPT5_CONVERSATION = _features(_feature("conversation", "openai1", "gpt-5"))
O4_AND_GPT5 = _features(
    _feature("conversation", "openai1", "o4-mini"),
    _feature("camera_image_analysis", "openai1", "gpt-5"),
)
GPT5_AND_MINI = _features(
    _feature("conversation", "openai1", "gpt-5"),
    _feature("camera_image_analysis", "openai1", "gpt-5-mini"),
)


def _at(day: dt.date) -> Any:
    return patch(
        NOW,
        return_value=dt.datetime(
            day.year, day.month, day.day, 12, tzinfo=dt_util.get_default_time_zone()
        ),
    )


@pytest.fixture(autouse=True)
def entry(hass: HomeAssistant) -> MockConfigEntry:
    """Register ENTRY_ID: HA 2026.11 links each issue to an existing entry."""
    registered = MockConfigEntry(domain=DOMAIN, entry_id=ENTRY_ID, data={})
    registered.add_to_hass(hass)
    return registered


def _ids(hass: HomeAssistant) -> dict[str, str]:
    """Map each present issue's name (see _name) to its id."""
    found: dict[str, str] = {}
    for domain, an_id in ir.async_get(hass).issues:
        parsed = parse_issue_id(an_id) if domain == DOMAIN else None
        if parsed is not None:
            name = "_".join(parsed)
            assert name not in found, f"two ids for {name}"
            found[name] = an_id
    return found


def _issue(hass: HomeAssistant, name: str) -> ir.IssueEntry | None:
    an_id = _ids(hass).get(name)
    return None if an_id is None else ir.async_get(hass).async_get_issue(DOMAIN, an_id)


def _ignore(hass: HomeAssistant, name: str) -> None:
    ir.async_ignore_issue(hass, DOMAIN, _ids(hass)[name], ignore=True)


def _present(hass: HomeAssistant) -> set[str]:
    return {i for i in ALL_IDS if _issue(hass, i) is not None}


def _placeholder(issue: ir.IssueEntry | None) -> str:
    assert issue is not None
    assert issue.translation_placeholders is not None
    return issue.translation_placeholders["features"]


async def _fire(hass: HomeAssistant, day: dt.date) -> None:
    with _at(day):
        async_fire_time_changed(
            hass, dt_util.start_of_local_day(day) + dt.timedelta(seconds=1)
        )
        await hass.async_block_till_done()


@pytest.mark.parametrize(
    ("model", "replacement"),
    [
        ("gpt-5", "gpt-6.1-sol"),
        ("gpt-5-mini", "gpt-6.1-terra"),
        ("gpt-5-nano", "gpt-6-luna"),
        ("o4-mini", "gpt-6.1-terra"),
        ("gpt-4.1-nano", "gpt-6-luna"),
        (" GPT-5-Nano ", "gpt-6-luna"),
        ("gpt-5-2025-08-07", "gpt-6.1-sol"),
        ("gpt-4o", "gpt-6-luna"),
        ("gpt-4o-mini", "gpt-6-luna"),
        ("gpt-4.1", "gpt-6-luna"),
        ("gpt-4.1-mini", "gpt-6-luna"),
        ("gpt-4o-2024-11-20", "gpt-6-luna"),
    ],
)
def test_retired_ids_and_their_snapshots_are_known(
    model: str, replacement: str
) -> None:
    retirement = retirement_for(model)
    assert retirement is not None
    assert retirement.replacement == replacement


@pytest.mark.parametrize(
    "model",
    ["gpt-6-luna", "gpt-6.1-terra", "gpt-5.6-sol", "gpt-4o-mini-tts", "", None, 5],
)
def test_current_models_are_not_retired(model: object) -> None:
    assert retirement_for(model) is None


def test_every_replacement_is_offered_in_the_openai_lists() -> None:
    """The issue tells the user to pick it, so the dropdown must have it."""
    offered = {
        m
        for lst in (
            CHAT_MODEL_OPENAI_SUPPORTED,
            VLM_OPENAI_SUPPORTED,
            SUMMARIZATION_MODEL_OPENAI_SUPPORTED,
        )
        for m in get_args(lst)
    }
    for retirement in RETIRED_OPENAI_MODELS.values():
        assert retirement.replacement in offered


def test_no_offered_chat_model_is_retired() -> None:
    """A new setup must not be able to pick a model with a notice on it."""
    for lst in (
        CHAT_MODEL_OPENAI_SUPPORTED,
        VLM_OPENAI_SUPPORTED,
        SUMMARIZATION_MODEL_OPENAI_SUPPORTED,
    ):
        for model in get_args(lst):
            assert retirement_for(model) is None, model


@pytest.mark.parametrize("category", ["chat", "vlm", "summarization", "sentinel"])
def test_compatible_pickers_offer_their_own_default(category: str) -> None:
    """Dropping gpt-4o from OpenAI's lists must not drop it from these."""
    spec = MODEL_CATEGORY_SPECS[category]
    default = spec["recommended_models"]["openai_compatible"]
    assert spec["providers"]["openai_compatible"][0] == default
    openai_models = spec["providers"]["openai"]
    assert spec["providers"]["openai_compatible"][1:] == [
        m for m in openai_models if m != default
    ]


def test_every_offered_tts_model_is_covered() -> None:
    """All three speech models shut down; none may slip past the TTS notice."""
    offered = set(get_args(TTS_MODEL_OPENAI_SUPPORTED))
    assert OPENAI_REALTIME_TTS_MODEL in offered
    assert retirement_for(OPENAI_REALTIME_TTS_MODEL, RETIRED_OPENAI_TTS_MODELS) is None
    for model in offered - {OPENAI_REALTIME_TTS_MODEL}:
        retirement = retirement_for(model, RETIRED_OPENAI_TTS_MODELS)
        assert retirement is not None
        assert retirement.shutdown == TTS
        assert retirement.replacement == OPENAI_REALTIME_TTS_MODEL


def test_tts_and_chat_tables_do_not_read_each_other() -> None:
    assert retirement_for("gpt-4o-mini-tts") is None
    assert retirement_for("gpt-4o", RETIRED_OPENAI_TTS_MODELS) is None
    assert retirement_for("gpt-4o-mini-tts-2025-12-15", RETIRED_OPENAI_TTS_MODELS)


def test_retired_tts_uses_name_each_provider() -> None:
    uses = retired_tts_uses(
        [("Kitchen", "tts-1-hd"), ("Other", "gpt-realtime-2.1-mini")]
    )
    assert [(u.feature, u.model) for u in uses] == [("Kitchen", "tts-1-hd")]


def _tts_subentry(sub_id: str, title: str, data: dict[str, Any]) -> dict[str, Any]:
    return {
        "subentry_type": SUBENTRY_TYPE_TTS_PROVIDER,
        "subentry_id": sub_id,
        "title": title,
        "unique_id": None,
        "data": data,
    }


def test_saved_tts_models_reads_only_openai_tts_providers() -> None:
    """Local servers may serve any name; a missing model is the entity default."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        subentries_data=cast(
            "Any",
            [
                _tts_subentry(
                    "t1",
                    "Picked",
                    {"provider_type": "openai", "model": {"model_name": "tts-1"}},
                ),
                _tts_subentry("t2", "Defaulted", {"provider_type": "openai"}),
                _tts_subentry("t3", "Untyped", {"model": {}}),
                _tts_subentry(
                    "t4",
                    "Speaches",
                    {"provider_type": "local", "model": {"model_name": "tts-1"}},
                ),
                {
                    "subentry_type": "model_provider",
                    "subentry_id": "p1",
                    "title": "OpenAI",
                    "unique_id": None,
                    "data": {"model": {"model_name": "tts-1"}},
                },
            ],
        ),
    )
    # A provider with no saved model speaks the current default, which is
    # not retiring.
    assert sorted(saved_tts_models(entry)) == [
        ("Defaulted", OPENAI_REALTIME_TTS_MODEL),
        ("Picked", "tts-1"),
        ("Untyped", OPENAI_REALTIME_TTS_MODEL),
    ]


def test_every_offered_stt_model_is_covered() -> None:
    """Every transcription model but the default shuts down on one date."""
    offered = set(get_args(STT_MODEL_OPENAI_SUPPORTED))
    current = RECOMMENDED_OPENAI_STT_MODEL
    assert retirement_for(current, RETIRED_OPENAI_STT_MODELS) is None
    for model in offered - {current}:
        assert retirement_for(model, RETIRED_OPENAI_STT_MODELS) == (STT, current)


def test_a_dated_stt_snapshot_keeps_its_own_earlier_date() -> None:
    early = retirement_for(
        "gpt-4o-mini-transcribe-2025-03-20", RETIRED_OPENAI_STT_MODELS
    )
    late = retirement_for(
        "gpt-4o-mini-transcribe-2025-12-15", RETIRED_OPENAI_STT_MODELS
    )
    assert early is not None
    assert late is not None
    assert (early.shutdown, late.shutdown) == (dt.date(2027, 1, 20), STT)


def _stt_entry(hass: HomeAssistant) -> MockConfigEntry:
    """Return an entry with STT providers on OpenAI and on a local server."""

    def _stt(sub_id: str, title: str, data: dict[str, Any]) -> dict[str, Any]:
        return {
            **_tts_subentry(sub_id, title, data),
            "subentry_type": SUBENTRY_TYPE_STT_PROVIDER,
        }

    whisper = {"model_name": "whisper-1"}
    entry = MockConfigEntry(
        domain=DOMAIN,
        entry_id=ENTRY_ID,
        subentries_data=cast(
            "Any",
            [
                _stt("s1", "STT - OpenAI", {"provider_type": "openai"}),
                _stt("s2", "Old", {"provider_type": "openai", "model": whisper}),
                _stt(
                    "s3",
                    "Speaches",
                    {
                        "provider_type": "local",
                        "settings": {"base_url": "http://speaches:8000/v1"},
                        "model": whisper,
                    },
                ),
                _stt(
                    "s4",
                    "Local at OpenAI",
                    {
                        "provider_type": "local",
                        "settings": {"base_url": "https://api.openai.com/v1"},
                        "model": whisper,
                    },
                ),
            ],
        ),
    )
    entry.add_to_hass(hass)
    return entry


@pytest.mark.asyncio
async def test_stt_providers_on_openai_get_a_warning_until_they_switch(
    hass: HomeAssistant,
) -> None:
    """A warning before and after the date; deleting the providers clears it."""
    entry = _stt_entry(hass)
    assert sorted(saved_stt_models(entry)) == [
        ("Local at OpenAI", "whisper-1"),
        ("Old", "whisper-1"),
        ("STT - OpenAI", RECOMMENDED_OPENAI_STT_MODEL),
    ]
    assert saved_tts_models(entry) == []
    warning = _name(ISSUE_RETIRED_OPENAI_STT_MODEL, STT, ENTRY_ID)

    for day in (dt.date(2026, 12, 11), dt.date(2027, 3, 1)):
        with _at(day):
            async_setup_retired_model_issue(hass, entry)
        issue = _issue(hass, warning)
        assert issue is not None
        assert issue.severity == ir.IssueSeverity.WARNING
        assert issue.translation_key == ISSUE_RETIRED_OPENAI_STT_MODEL
        assert _placeholder(issue) == (
            "- **Old**: `whisper-1` → `gpt-transcribe` (2027-02-26)\n"
            "- **Local at OpenAI**: `whisper-1` → `gpt-transcribe` (2027-02-26)"
        )

    for sub_id in ("s2", "s4"):
        hass.config_entries.async_remove_subentry(entry, sub_id)
    await hass.async_block_till_done()
    assert _issue(hass, warning) is None
    await entry._async_process_on_unload(hass)


def test_only_features_running_on_openai_are_reported() -> None:
    """A compatible server or Ollama may serve any name; it is not OpenAI's."""
    uses = retired_model_uses(
        _features(
            _feature("conversation", "openai1", "gpt-5"),
            _feature("camera_image_analysis", "openai1", "gpt-6-luna"),
            _feature("conversation_summary", "compat1", "gpt-5-nano"),
        ),
        PROVIDERS,
    )
    assert [(u.feature, u.model) for u in uses] == [("Conversation", "gpt-5")]


def test_a_pin_to_a_deleted_provider_is_checked_where_it_runs() -> None:
    """Runtime keeps the model on the next OpenAI account; so must the check."""
    providers = {"openai2": _provider("openai2", "openai")}
    uses = retired_model_uses(
        _features(_feature("conversation", "openai-deleted", "gpt-5")), providers
    )
    assert [(u.feature, u.model) for u in uses] == [("Conversation", "gpt-5")]


@pytest.mark.asyncio
@pytest.mark.parametrize("day", [dt.date(2026, 12, 1), dt.date(2026, 12, 10)])
async def test_before_the_shutdown_only_its_warning_is_raised(
    hass: HomeAssistant, day: dt.date
) -> None:
    features = _features(
        _feature("conversation", "openai1", "gpt-5"),
        _feature("camera_image_analysis", "openai1", "gpt-5-nano"),
    )
    with _at(day):
        next_date = async_sync_retired_model_issue(hass, ENTRY_ID, features, PROVIDERS)

    assert next_date == GPT5
    assert _present(hass) == {_warning(GPT5)}
    issue = _issue(hass, _warning(GPT5))
    assert issue is not None
    assert issue.severity == ir.IssueSeverity.WARNING
    assert issue.translation_key == ISSUE_RETIRED_OPENAI_MODEL
    assert _placeholder(issue) == (
        "- **Conversation**: `gpt-5` → `gpt-6.1-sol` (2026-12-11)\n"
        "- **Camera Image Analysis**: `gpt-5-nano` → `gpt-6-luna` (2026-12-11)"
    )


@pytest.mark.asyncio
async def test_on_the_shutdown_day_it_moves_to_the_error(hass: HomeAssistant) -> None:
    with _at(GPT5):
        next_date = async_sync_retired_model_issue(
            hass, ENTRY_ID, GPT5_CONVERSATION, PROVIDERS
        )

    assert next_date is None
    assert _present(hass) == {_error(GPT5)}
    issue = _issue(hass, _error(GPT5))
    assert issue is not None
    assert issue.severity == ir.IssueSeverity.ERROR
    assert issue.translation_key == ISSUE_RETIRED_OPENAI_MODEL_SHUT_DOWN


@pytest.mark.asyncio
async def test_each_shutdown_date_gets_its_own_issue(hass: HomeAssistant) -> None:
    with _at(dt.date(2026, 12, 1)):
        async_sync_retired_model_issue(hass, ENTRY_ID, O4_AND_GPT5, PROVIDERS)

    assert _present(hass) == {_error(O4), _warning(GPT5)}
    assert "`o4-mini`" in _placeholder(_issue(hass, _error(O4)))
    assert "`gpt-5`" in _placeholder(_issue(hass, _warning(GPT5)))


@pytest.mark.asyncio
async def test_an_ignored_warning_does_not_hide_the_shutdown_error(
    hass: HomeAssistant,
) -> None:
    """HA keeps a dismissal through an update, so the error needs its own id."""
    with _at(dt.date(2026, 12, 1)):
        async_sync_retired_model_issue(hass, ENTRY_ID, GPT5_CONVERSATION, PROVIDERS)
    _ignore(hass, _warning(GPT5))

    with _at(GPT5):
        async_sync_retired_model_issue(hass, ENTRY_ID, GPT5_CONVERSATION, PROVIDERS)

    error = _issue(hass, _error(GPT5))
    assert error is not None
    assert error.dismissed_version is None


@pytest.mark.asyncio
async def test_an_ignored_earlier_error_does_not_hide_a_later_shutdown(
    hass: HomeAssistant,
) -> None:
    """Ignoring o4-mini's error must not swallow gpt-5's on 2026-12-11."""
    with _at(dt.date(2026, 12, 1)):
        async_sync_retired_model_issue(hass, ENTRY_ID, O4_AND_GPT5, PROVIDERS)
    _ignore(hass, _error(O4))

    with _at(GPT5):
        async_sync_retired_model_issue(hass, ENTRY_ID, O4_AND_GPT5, PROVIDERS)

    later = _issue(hass, _error(GPT5))
    assert later is not None
    assert later.dismissed_version is None
    assert "`o4-mini`" not in _placeholder(later)


# Before the shutdown the issue is the warning; from that day it is the error.
_PHASES = pytest.mark.parametrize(
    ("first", "second", "name"),
    [
        (dt.date(2026, 12, 1), dt.date(2026, 12, 2), _warning(GPT5)),
        (GPT5, GPT5 + dt.timedelta(days=1), _error(GPT5)),
    ],
    ids=["warning", "error"],
)


@pytest.mark.asyncio
@_PHASES
async def test_an_ignored_issue_shows_again_when_a_same_day_model_is_added(
    hass: HomeAssistant, first: dt.date, second: dt.date, name: str
) -> None:
    """A feature moved onto another model retiring that day is not hidden (#1113)."""
    with _at(first):
        async_sync_retired_model_issue(hass, ENTRY_ID, GPT5_CONVERSATION, PROVIDERS)
    _ignore(hass, name)
    ignored_id = _ids(hass)[name]

    with _at(second):
        async_sync_retired_model_issue(hass, ENTRY_ID, GPT5_AND_MINI, PROVIDERS)

    issue = _issue(hass, name)
    assert issue is not None
    assert issue.issue_id != ignored_id
    assert issue.dismissed_version is None
    assert "`gpt-5`" in _placeholder(issue)
    assert "`gpt-5-mini`" in _placeholder(issue)
    assert _present(hass) == {name}


@pytest.mark.asyncio
@_PHASES
async def test_the_same_lines_keep_the_same_id_and_their_dismissal(
    hass: HomeAssistant, first: dt.date, second: dt.date, name: str
) -> None:
    """Feature order and re-syncs do not move the id."""
    reordered = _features(*reversed(list(GPT5_AND_MINI.values())))
    with _at(first):
        async_sync_retired_model_issue(hass, ENTRY_ID, GPT5_AND_MINI, PROVIDERS)
    _ignore(hass, name)
    before = _ids(hass)
    with _at(second):
        async_sync_retired_model_issue(hass, ENTRY_ID, reordered, PROVIDERS)

    assert _ids(hass) == before
    issue = _issue(hass, name)
    assert issue is not None
    assert issue.dismissed_version is not None


def test_the_id_changes_with_its_lines() -> None:
    gpt5 = retired_model_uses(GPT5_CONVERSATION, PROVIDERS)
    nano = retired_model_uses(
        _features(_feature("conversation", "openai1", "gpt-5-nano")), PROVIDERS
    )
    key = ISSUE_RETIRED_OPENAI_MODEL
    assert issue_id(key, GPT5, ENTRY_ID, gpt5) != issue_id(key, GPT5, ENTRY_ID, nano)
    assert parse_issue_id(issue_id(key, GPT5, ENTRY_ID, gpt5)) == (
        key,
        "20261211",
        ENTRY_ID,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stale_id",
    [
        # A build before #1113: no digest.
        f"{ISSUE_RETIRED_OPENAI_MODEL}_20261211_{ENTRY_ID}",
        # A date a later release drops from the table.
        f"{ISSUE_RETIRED_OPENAI_MODEL_SHUT_DOWN}_20250101_0123abcd_{ENTRY_ID}",
    ],
)
async def test_ids_the_tables_no_longer_name_are_cleared(
    hass: HomeAssistant, stale_id: str
) -> None:
    for an_id in (stale_id, f"{ISSUE_RETIRED_OPENAI_MODEL}_20261211_other-entry"):
        ir.async_create_issue(
            hass,
            DOMAIN,
            an_id,
            is_fixable=False,
            severity=ir.IssueSeverity.WARNING,
            translation_key=ISSUE_RETIRED_OPENAI_MODEL,
        )
    with _at(dt.date(2026, 12, 1)):
        async_sync_retired_model_issue(hass, ENTRY_ID, GPT5_CONVERSATION, PROVIDERS)

    registry = ir.async_get(hass)
    assert registry.async_get_issue(DOMAIN, stale_id) is None
    # Another entry's issue is not this entry's to delete.
    assert (
        registry.async_get_issue(
            DOMAIN, f"{ISSUE_RETIRED_OPENAI_MODEL}_20261211_other-entry"
        )
        is not None
    )
    assert _present(hass) == {_warning(GPT5)}


@pytest.mark.asyncio
async def test_a_tts_provider_gets_its_own_issue(hass: HomeAssistant) -> None:
    """Its own text and id next to a chat one, naming the Realtime model."""
    with _at(dt.date(2026, 12, 1)):
        next_date = async_sync_retired_model_issue(
            hass, ENTRY_ID, GPT5_CONVERSATION, PROVIDERS, TTS_ON_OPENAI
        )

    assert next_date == GPT5
    assert _present(hass) == {_warning(GPT5), _tts_warning()}
    issue = _issue(hass, _tts_warning())
    assert issue is not None
    assert issue.severity == ir.IssueSeverity.WARNING
    assert issue.translation_key == ISSUE_RETIRED_OPENAI_TTS_MODEL
    assert _placeholder(issue) == (
        "- **TTS - OpenAI**: `gpt-4o-mini-tts` → `gpt-realtime-2.1-mini` (2027-01-06)"
    )
    assert "gpt-4o-mini-tts" not in _placeholder(_issue(hass, _warning(GPT5)))


@pytest.mark.asyncio
async def test_the_tts_issue_stays_a_warning_after_its_date(
    hass: HomeAssistant,
) -> None:
    """Speech goes on with the Realtime model, so it never says "not speaking"."""
    with _at(TTS):
        next_date = async_sync_retired_model_issue(
            hass, ENTRY_ID, {}, PROVIDERS, TTS_ON_OPENAI
        )

    assert next_date is None
    assert _present(hass) == {_tts_warning()}
    issue = _issue(hass, _tts_warning())
    assert issue is not None
    assert issue.severity == ir.IssueSeverity.WARNING


@pytest.mark.asyncio
async def test_an_error_from_an_older_release_is_deleted(
    hass: HomeAssistant,
) -> None:
    """3.46.1 raised the TTS error on the date; this release replaces it."""
    stale = f"{ISSUE_RETIRED_OPENAI_TTS_MODEL_SHUT_DOWN}_20270106_01234567_{ENTRY_ID}"
    ir.async_create_issue(
        hass,
        DOMAIN,
        stale,
        is_fixable=False,
        severity=ir.IssueSeverity.ERROR,
        translation_key=ISSUE_RETIRED_OPENAI_TTS_MODEL_SHUT_DOWN,
    )
    with _at(dt.date(2027, 1, 7)):
        async_sync_retired_model_issue(hass, ENTRY_ID, {}, PROVIDERS, TTS_ON_OPENAI)

    assert _issue(hass, stale) is None
    assert _present(hass) == {_tts_warning()}


TTS_ENTRY_ID = "entry-tts"


def _tts_entry(hass: HomeAssistant) -> MockConfigEntry:
    """Return an entry holding one OpenAI TTS provider on a retiring model."""
    tts_entry = MockConfigEntry(
        domain=DOMAIN,
        entry_id=TTS_ENTRY_ID,
        subentries_data=cast(
            "Any",
            [
                _tts_subentry(
                    "tts1",
                    "TTS - OpenAI",
                    {
                        "provider_type": "openai",
                        "model": {"model_name": "gpt-4o-mini-tts"},
                    },
                )
            ],
        ),
    )
    tts_entry.add_to_hass(hass)
    return tts_entry


def _tts_present(hass: HomeAssistant) -> set[str]:
    ids = {_tts_warning(TTS, TTS_ENTRY_ID), _tts_error(TTS, TTS_ENTRY_ID)}
    return {i for i in ids if _issue(hass, i) is not None}


@pytest.mark.asyncio
async def test_a_loaded_entry_keeps_tts_a_warning_and_moves_chat_to_its_error(
    hass: HomeAssistant,
) -> None:
    """Only the chat date arms the timer; the TTS warning outlives Jan 6."""
    tts_entry = _tts_entry(hass)
    features = _features(_feature("conversation", "openai1", "gpt-4o"))
    with _at(dt.date(2026, 12, 20)):
        async_setup_retired_model_issue(hass, tts_entry, _reader(features))
    assert _tts_present(hass) == {_tts_warning(TTS, TTS_ENTRY_ID)}
    assert _issue(hass, _warning(GPT4O, TTS_ENTRY_ID)) is not None

    await _fire(hass, TTS)
    assert _tts_present(hass) == {_tts_warning(TTS, TTS_ENTRY_ID)}
    assert _issue(hass, _warning(GPT4O, TTS_ENTRY_ID)) is not None

    await _fire(hass, GPT4O)
    assert _tts_present(hass) == {_tts_warning(TTS, TTS_ENTRY_ID)}
    assert _issue(hass, _error(GPT4O, TTS_ENTRY_ID)) is not None
    await tts_entry._async_process_on_unload(hass)


@pytest.mark.asyncio
async def test_deleting_the_tts_provider_clears_its_issue_at_once(
    hass: HomeAssistant,
) -> None:
    """
    HA reloads nothing when a subentry is deleted.

    Without a re-read, the warning stayed until a restart and turned into a
    false "not speaking" error on 2027-01-06.
    """
    tts_entry = _tts_entry(hass)
    with _at(dt.date(2026, 12, 15)):
        async_setup_retired_model_issue(hass, tts_entry, _reader({}))
    assert _tts_present(hass) == {_tts_warning(TTS, TTS_ENTRY_ID)}

    with _at(dt.date(2026, 12, 15)):
        hass.config_entries.async_remove_subentry(tts_entry, "tts1")
        await hass.async_block_till_done()
    assert _tts_present(hass) == set()

    await _fire(hass, TTS)
    assert _tts_present(hass) == set()
    await tts_entry._async_process_on_unload(hass)


@pytest.mark.asyncio
async def test_moving_the_tts_provider_off_openai_clears_its_issue(
    hass: HomeAssistant,
) -> None:
    tts_entry = _tts_entry(hass)
    with _at(dt.date(2026, 12, 15)):
        async_setup_retired_model_issue(hass, tts_entry, _reader({}))
        hass.config_entries.async_update_subentry(
            tts_entry,
            tts_entry.subentries["tts1"],
            data={"provider_type": "local", "model": {"model_name": "kokoro"}},
        )
        await hass.async_block_till_done()

    assert _tts_present(hass) == set()
    await tts_entry._async_process_on_unload(hass)


@pytest.mark.asyncio
async def test_unload_stops_watching_the_entry(hass: HomeAssistant) -> None:
    """After unload, a deleted provider is left for the next setup to sync."""
    tts_entry = _tts_entry(hass)
    with _at(dt.date(2026, 12, 15)):
        async_setup_retired_model_issue(hass, tts_entry, _reader({}))
    await tts_entry._async_process_on_unload(hass)

    with _at(dt.date(2026, 12, 15)):
        hass.config_entries.async_remove_subentry(tts_entry, "tts1")
        await hass.async_block_till_done()

    assert _tts_present(hass) == {_tts_warning(TTS, TTS_ENTRY_ID)}


@pytest.mark.asyncio
async def test_deleting_an_openai_account_clears_its_feature_lines_at_once(
    hass: HomeAssistant,
) -> None:
    """
    A deleted model provider reloads nothing either.

    The feature lines must follow the entry, not a setup-time snapshot, or the
    deleted account's warning turns into a false error on 2026-12-11.
    """
    tts_entry = _tts_entry(hass)

    def _read(e: ConfigEntry) -> SavedInputs:
        on_openai = "tts1" in e.subentries
        return SavedInputs(GPT5_CONVERSATION if on_openai else {}, PROVIDERS, [])

    with _at(dt.date(2026, 12, 1)):
        async_setup_retired_model_issue(hass, tts_entry, _read)
    assert _issue(hass, _warning(GPT5, TTS_ENTRY_ID)) is not None

    with _at(dt.date(2026, 12, 1)):
        hass.config_entries.async_remove_subentry(tts_entry, "tts1")
        await hass.async_block_till_done()
    assert _issue(hass, _warning(GPT5, TTS_ENTRY_ID)) is None

    await _fire(hass, GPT5)
    assert _issue(hass, _error(GPT5, TTS_ENTRY_ID)) is None
    await tts_entry._async_process_on_unload(hass)


@pytest.mark.asyncio
async def test_a_failed_sync_is_retried_on_the_next_change(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The snapshot is taken only after a sync succeeds."""
    tts_entry = _tts_entry(hass)
    real_sync = guard_module.async_sync_retired_model_issue
    with _at(dt.date(2026, 12, 15)):
        async_setup_retired_model_issue(hass, tts_entry, _reader({}))

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        msg = "registry fault"
        raise RuntimeError(msg)

    monkeypatch.setattr(guard_module, "async_sync_retired_model_issue", _boom)
    with _at(dt.date(2026, 12, 15)):
        hass.config_entries.async_update_entry(tts_entry, title="first")
        hass.config_entries.async_remove_subentry(tts_entry, "tts1")
        await hass.async_block_till_done()
    assert _tts_present(hass) == {_tts_warning(TTS, TTS_ENTRY_ID)}

    monkeypatch.setattr(guard_module, "async_sync_retired_model_issue", real_sync)
    with _at(dt.date(2026, 12, 15)):
        hass.config_entries.async_update_entry(tts_entry, title="second")
        await hass.async_block_till_done()
    assert _tts_present(hass) == set()
    await tts_entry._async_process_on_unload(hass)


@pytest.mark.asyncio
async def test_after_the_dates_deleting_tts_drops_only_its_warning(
    hass: HomeAssistant,
) -> None:
    """Past both dates: the TTS warning goes with its provider, the chat error stays."""
    tts_entry = _tts_entry(hass)
    late = dt.date(2027, 1, 7)
    with _at(late):
        async_setup_retired_model_issue(hass, tts_entry, _reader(GPT5_CONVERSATION))
    assert _tts_present(hass) == {_tts_warning(TTS, TTS_ENTRY_ID)}
    assert _issue(hass, _error(GPT5, TTS_ENTRY_ID)) is not None

    with _at(late):
        hass.config_entries.async_remove_subentry(tts_entry, "tts1")
        await hass.async_block_till_done()
    assert _tts_present(hass) == set()
    assert _issue(hass, _error(GPT5, TTS_ENTRY_ID)) is not None
    await tts_entry._async_process_on_unload(hass)


@pytest.mark.asyncio
async def test_unload_keeps_the_errors_and_clear_drops_them(
    hass: HomeAssistant,
) -> None:
    tts_entry = _tts_entry(hass)
    late = dt.date(2027, 1, 7)
    with _at(late):
        async_setup_retired_model_issue(hass, tts_entry, _reader(GPT5_CONVERSATION))
    await tts_entry._async_process_on_unload(hass)
    assert _tts_present(hass) == {_tts_warning(TTS, TTS_ENTRY_ID)}
    assert _issue(hass, _error(GPT5, TTS_ENTRY_ID)) is not None

    async_clear_retired_model_issue(hass, TTS_ENTRY_ID)
    assert _tts_present(hass) == set()
    assert _issue(hass, _error(GPT5, TTS_ENTRY_ID)) is None


@pytest.mark.asyncio
async def test_deleting_one_of_two_identical_tts_providers_resyncs(
    hass: HomeAssistant,
) -> None:
    """Same title and model on two providers: the count changes, not the set."""
    tts_entry = _tts_entry(hass)
    hass.config_entries.async_add_subentry(
        tts_entry,
        ConfigSubentry(
            data=MappingProxyType(
                {"provider_type": "openai", "model": {"model_name": "gpt-4o-mini-tts"}}
            ),
            subentry_id="tts2",
            subentry_type=SUBENTRY_TYPE_TTS_PROVIDER,
            title="TTS - OpenAI",
            unique_id=None,
        ),
    )
    with _at(dt.date(2026, 12, 15)):
        async_setup_retired_model_issue(hass, tts_entry, _reader({}))
    warning = _issue(hass, _tts_warning(TTS, TTS_ENTRY_ID))
    assert _placeholder(warning).count("TTS - OpenAI") == 2

    with _at(dt.date(2026, 12, 15)):
        hass.config_entries.async_remove_subentry(tts_entry, "tts2")
        await hass.async_block_till_done()
    warning = _issue(hass, _tts_warning(TTS, TTS_ENTRY_ID))
    assert _placeholder(warning).count("TTS - OpenAI") == 1
    await tts_entry._async_process_on_unload(hass)


@pytest.mark.asyncio
async def test_a_fault_at_the_shutdown_timer_retries_later(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """A spent timer whose re-check fails arms a retry instead of stopping."""
    tts_entry = _tts_entry(hass)
    fail = {"on": False}

    def _read(e: ConfigEntry) -> SavedInputs:
        if fail["on"]:
            msg = "malformed subentry"
            raise RuntimeError(msg)
        return _reader(_features(_feature("conversation", "openai1", "gpt-4o")))(e)

    with _at(dt.date(2026, 12, 15)):
        async_setup_retired_model_issue(hass, tts_entry, _read)
    fail["on"] = True
    await _fire(hass, GPT4O)
    assert "Could not re-check features for retired OpenAI models" in caplog.text
    assert _issue(hass, _warning(GPT4O, TTS_ENTRY_ID)) is not None

    fail["on"] = False
    with _at(GPT4O):
        async_fire_time_changed(
            hass, dt_util.start_of_local_day(GPT4O) + dt.timedelta(hours=1, seconds=2)
        )
        await hass.async_block_till_done()
    assert _issue(hass, _error(GPT4O, TTS_ENTRY_ID)) is not None
    await tts_entry._async_process_on_unload(hass)


@pytest.mark.asyncio
async def test_an_unrelated_entry_change_does_not_resync(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """State transitions fire the same signal; only a TTS change re-syncs."""
    tts_entry = _tts_entry(hass)
    calls: list[str] = []
    real_sync = guard_module.async_sync_retired_model_issue

    def _counting_sync(*args: Any, **kwargs: Any) -> dt.date | None:
        calls.append("sync")
        return real_sync(*args, **kwargs)

    monkeypatch.setattr(guard_module, "async_sync_retired_model_issue", _counting_sync)
    with _at(dt.date(2026, 12, 15)):
        async_setup_retired_model_issue(hass, tts_entry, _reader({}))
        hass.config_entries.async_update_entry(tts_entry, title="renamed")
        await hass.async_block_till_done()

    assert calls == ["sync"]
    await tts_entry._async_process_on_unload(hass)


@pytest.mark.asyncio
async def test_switching_the_tts_provider_clears_its_issue(
    hass: HomeAssistant,
) -> None:
    with _at(dt.date(2026, 12, 1)):
        async_sync_retired_model_issue(hass, ENTRY_ID, {}, PROVIDERS, TTS_ON_OPENAI)
        async_sync_retired_model_issue(hass, ENTRY_ID, {}, PROVIDERS, [])

    assert _present(hass) == set()


@pytest.mark.asyncio
async def test_switching_the_model_clears_the_issue(hass: HomeAssistant) -> None:
    with _at(dt.date(2026, 12, 1)):
        async_sync_retired_model_issue(hass, ENTRY_ID, O4_AND_GPT5, PROVIDERS)
        async_sync_retired_model_issue(
            hass,
            ENTRY_ID,
            _features(_feature("conversation", "openai1", "gpt-6.1-sol")),
            PROVIDERS,
        )

    assert _present(hass) == set()


@pytest.mark.asyncio
async def test_clear_drops_every_issue(hass: HomeAssistant) -> None:
    with _at(dt.date(2026, 12, 1)):
        async_sync_retired_model_issue(
            hass, ENTRY_ID, O4_AND_GPT5, PROVIDERS, TTS_ON_OPENAI
        )

    async_clear_retired_model_issue(hass, ENTRY_ID)

    assert _present(hass) == set()


@pytest.mark.asyncio
async def test_a_loaded_entry_moves_each_date_to_its_error(
    hass: HomeAssistant, entry: MockConfigEntry
) -> None:
    """No restart needed: a timer fires at each shutdown day and re-arms."""
    with _at(dt.date(2026, 10, 1)):
        async_setup_retired_model_issue(hass, entry, _reader(O4_AND_GPT5))
    assert _present(hass) == {_warning(O4), _warning(GPT5)}

    await _fire(hass, O4)
    assert _present(hass) == {_error(O4), _warning(GPT5)}

    await _fire(hass, GPT5)
    assert _present(hass) == {_error(O4), _error(GPT5)}


@pytest.mark.asyncio
async def test_unload_cancels_the_shutdown_timer(
    hass: HomeAssistant, entry: MockConfigEntry
) -> None:
    with _at(dt.date(2026, 12, 10)):
        async_setup_retired_model_issue(hass, entry, _reader(GPT5_CONVERSATION))

    await entry._async_process_on_unload(hass)
    await _fire(hass, GPT5)

    assert _present(hass) == {_warning(GPT5)}


@pytest.mark.parametrize(
    "name",
    [
        "strings.json",
        "translations/en.json",
        "translations/cs.json",
        "translations/zh-Hans.json",
    ],
)
@pytest.mark.parametrize(
    "key",
    [
        ISSUE_RETIRED_OPENAI_MODEL,
        ISSUE_RETIRED_OPENAI_MODEL_SHUT_DOWN,
        ISSUE_RETIRED_OPENAI_TTS_MODEL,
        ISSUE_RETIRED_OPENAI_COMPATIBLE_MODEL,
        ISSUE_RETIRED_OPENAI_COMPATIBLE_MODEL_SHUT_DOWN,
        ISSUE_RETIRED_OPENAI_MODEL_PROXY,
    ],
)
def test_each_issue_has_a_title_and_description(name: str, key: str) -> None:
    """A translation_key with no strings shows an empty repair card."""
    root = Path(__file__).parents[3] / "custom_components" / DOMAIN
    issues = json.loads((root / name).read_text(encoding="utf-8"))["issues"]
    assert issues[key]["title"]
    assert "{features}" in issues[key]["description"]


@pytest.mark.asyncio
async def test_each_issue_is_linked_to_its_entry(hass: HomeAssistant) -> None:
    """Linked, HA hides it while the entry is disabled, even mid setup retry."""
    with _at(dt.date(2026, 12, 1)):
        async_sync_retired_model_issue(hass, ENTRY_ID, O4_AND_GPT5, PROVIDERS)

    for an_id in (_error(O4), _warning(GPT5)):
        issue = _issue(hass, an_id)
        assert issue is not None
        assert issue.config_entry_id == ENTRY_ID


@pytest.mark.asyncio
async def test_a_fault_in_the_check_does_not_fail_setup(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The check only reports; it must never take the entry down."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    _patch_setup_dependencies(hass, monkeypatch, _fallback_setup_data())

    def _boom(*_args: object) -> None:
        msg = "boom"
        raise RuntimeError(msg)

    monkeypatch.setattr(hga_component, "async_setup_retired_model_issue", _boom)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)
    assert "Could not check features for retired OpenAI models" in caplog.text
    await _unload(hass, entry)


async def _setup_with_gpt5(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    disabled_by: ConfigEntryDisabler | None = None,
) -> tuple[MockConfigEntry, str]:
    entry = MockConfigEntry(domain=DOMAIN, data={}, disabled_by=disabled_by)
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(
        guard_module,
        "saved_inputs",
        lambda _: SavedInputs(GPT5_CONVERSATION, PROVIDERS, TTS_ON_OPENAI),
    )
    with _at(dt.date(2026, 12, 1)):
        assert await cast("Any", hga_component).async_setup_entry(hass, entry)
    return entry, _warning(GPT5, entry.entry_id)


async def _unload(hass: Any, entry: MockConfigEntry) -> None:
    assert await cast("Any", hga_component).async_unload_entry(hass, entry) is True
    # HA runs these on a real unload; a direct call to the hook does not.
    await entry._async_process_on_unload(hass)


@pytest.mark.asyncio
async def test_setup_reports_and_a_reload_keeps_the_dismissal(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unload leaves the issue (and an Ignore) for the next setup to re-sync."""
    entry, an_id = await _setup_with_gpt5(hass, monkeypatch)
    assert _issue(hass, an_id) is not None
    assert _issue(hass, _tts_warning(TTS, entry.entry_id)) is not None
    _ignore(hass, an_id)

    await _unload(hass, entry)

    issue = _issue(hass, an_id)
    assert issue is not None
    assert issue.dismissed_version is not None


@pytest.mark.asyncio
async def test_disabling_the_entry_drops_the_issue(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry, an_id = await _setup_with_gpt5(
        hass, monkeypatch, disabled_by=ConfigEntryDisabler.USER
    )
    assert _issue(hass, an_id) is not None

    await _unload(hass, entry)

    assert _issue(hass, an_id) is None


@pytest.mark.asyncio
async def test_removing_the_entry_drops_the_issue(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry, an_id = await _setup_with_gpt5(hass, monkeypatch)

    await _unload(hass, entry)
    await cast("Any", hga_component).async_remove_entry(hass, entry)

    assert _issue(hass, an_id) is None


# --- #1113 item 3: OpenAI reached through a compatible provider or a fine-tune


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://api.openai.com/v1", True),
        ("https://api.openai.com", True),
        ("api.openai.com/v1", True),
        (" https://API.OpenAI.com/v1/ ", True),
        ("https://eu.api.openai.com/v1", True),
        ("https://api.openai.com:443/v1", True),
        ("https://api.openai.com./v1", True),
        ("https://openrouter.ai/api/v1", False),
        ("http://litellm.lan:4000/v1", False),
        ("https://api.openai.com.evil.example/v1", False),
        ("https://notapi.openai.com/v1", False),
        ("", False),
        (None, False),
    ],
)
def test_openai_api_urls_are_told_apart(url: object, *, expected: bool) -> None:
    assert is_openai_api_url(url) is expected


@pytest.mark.parametrize(
    ("model", "replacement"),
    [
        ("ft:gpt-5-nano:acme::abc123", "gpt-6-luna"),
        ("ft:gpt-4o-mini-2024-07-18:acme:kitchen:abc123", "gpt-6-luna"),
        ("FT:GPT-5:acme::x", "gpt-6.1-sol"),
    ],
)
def test_a_fine_tune_retires_with_its_base_model(model: str, replacement: str) -> None:
    """OpenAI: fine-tunes follow the same shutdown schedule as their base."""
    retirement = retirement_for(model)
    assert retirement is not None
    assert retirement.replacement == replacement


@pytest.mark.parametrize("model", ["ft:gpt-6-luna:acme::x", "ft:", "ft:::"])
def test_a_fine_tune_of_a_current_model_is_not_retired(model: str) -> None:
    assert retirement_for(model) is None


CHAT_ONLY = frozenset({"chat"})
# Chat only, so the categories a test leaves without a feature do not run on it.
COMPAT_AT_OPENAI = _provider(
    "compat-openai", "openai_compatible", "https://api.openai.com/v1", CHAT_ONLY
)


def test_a_compatible_provider_at_openai_gets_its_own_list() -> None:
    """It reaches OpenAI, but its fix is a provider of type OpenAI (#1113)."""
    providers = {
        "compat-openai": COMPAT_AT_OPENAI,
        "openai1": _provider("openai1", "openai"),
    }
    features = _features(
        _feature("conversation", "compat-openai", "gpt-5"),
        _feature("camera_image_analysis", "openai1", "ft:gpt-5-nano:acme::x"),
    )
    assert [(u.feature, u.model) for u in retired_model_uses(features, providers)] == [
        ("Camera Image Analysis", "ft:gpt-5-nano:acme::x"),
    ]
    assert [
        (u.feature, u.model) for u in retired_compatible_uses(features, providers)
    ] == [("Conversation (compat-openai)", "gpt-5")]
    assert retired_proxy_uses(features, providers) == []


def test_no_saved_name_is_the_default_that_runs() -> None:
    """Setup sends the compatible default (gpt-4o) when no name is saved."""
    features = _features(_feature("conversation", "compat-openai", None))
    uses = retired_compatible_uses(features, {"compat-openai": COMPAT_AT_OPENAI})
    assert [(u.feature, u.model, u.retirement.shutdown) for u in uses] == [
        ("Conversation (compat-openai)", "gpt-4o", GPT4O)
    ]


def test_a_compatible_fallback_at_openai_runs_its_default() -> None:
    """A compatible fallback never inherits the primary's model; its default dies."""
    providers = {
        "ollama1": _provider("ollama1", "ollama"),
        "compat-openai": COMPAT_AT_OPENAI,
    }
    feature = _feature("conversation", "ollama1", "qwen3.8")
    feature.fallback_provider_ids = ["compat-openai"]
    uses = retired_compatible_uses(_features(feature), providers)
    assert [(u.feature, u.model) for u in uses] == [
        ("Conversation ↪ compat-openai", "gpt-4o")
    ]


def test_the_compatible_default_elsewhere_is_not_flagged() -> None:
    """Setup saves gpt-4o into every compatible feature; local servers ignore it."""
    router = _provider("router", "openai_compatible", "http://litellm.lan:4000/v1")
    for model in ("gpt-4o", None):
        features = _features(_feature("conversation", "router", model))
        assert retired_proxy_uses(features, {"router": router}) == []
    features = _features(_feature("conversation", "router", "openai/gpt-4o"))
    assert [
        (u.feature, u.model) for u in retired_proxy_uses(features, {"router": router})
    ] == [("Conversation (router)", "openai/gpt-4o")]


@pytest.mark.asyncio
async def test_the_compatible_list_moves_to_its_own_error(
    hass: HomeAssistant,
) -> None:
    features = _features(_feature("conversation", "compat-openai", "gpt-5"))
    providers = {"compat-openai": COMPAT_AT_OPENAI}
    with _at(dt.date(2026, 12, 1)):
        next_date = async_sync_retired_model_issue(hass, ENTRY_ID, features, providers)
    assert next_date == GPT5
    assert set(_ids(hass)) == {
        _name(ISSUE_RETIRED_OPENAI_COMPATIBLE_MODEL, GPT5, ENTRY_ID)
    }
    with _at(GPT5):
        async_sync_retired_model_issue(hass, ENTRY_ID, features, providers)
    error = _name(ISSUE_RETIRED_OPENAI_COMPATIBLE_MODEL_SHUT_DOWN, GPT5, ENTRY_ID)
    assert set(_ids(hass)) == {error}
    issue = _issue(hass, error)
    assert issue is not None
    assert issue.severity == ir.IssueSeverity.ERROR
    assert _placeholder(issue) == (
        "- **Conversation (compat-openai)**: `gpt-5` → `gpt-6.1-sol` (2026-12-11)"
    )


def test_another_compatible_server_gets_only_the_hedged_list() -> None:
    providers = {
        **PROVIDERS,
        "router": _provider("router", "openai_compatible", "https://openrouter.ai/v1"),
    }
    features = _features(
        _feature("conversation", "router", "openai/gpt-5"),
        _feature("conversation_summary", "compat1", "gpt-5-nano"),
        _feature("camera_image_analysis", "ollama1", "gpt-5-mini"),
    )
    assert [(u.feature, u.model) for u in retired_proxy_uses(features, providers)] == [
        ("Conversation (router)", "openai/gpt-5"),
        ("Conversation Summary (compat1)", "gpt-5-nano"),
    ]
    assert retired_model_uses(features, providers) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("day", [dt.date(2026, 12, 1), GPT5, dt.date(2027, 2, 1)])
async def test_the_hedged_warning_never_turns_into_the_error(
    hass: HomeAssistant, day: dt.date
) -> None:
    """Nothing says the proxy's requests fail, so no day claims they do."""
    features = _features(_feature("conversation_summary", "compat1", "gpt-5-nano"))
    with _at(day):
        next_date = async_sync_retired_model_issue(hass, ENTRY_ID, features, PROVIDERS)

    assert next_date is None  # no error to move to, so no timer
    assert set(_ids(hass)) == {_name(ISSUE_RETIRED_OPENAI_MODEL_PROXY, GPT5, ENTRY_ID)}
    issue = _issue(hass, _name(ISSUE_RETIRED_OPENAI_MODEL_PROXY, GPT5, ENTRY_ID))
    assert issue is not None
    assert issue.severity == ir.IssueSeverity.WARNING
    assert issue.translation_key == ISSUE_RETIRED_OPENAI_MODEL_PROXY
    assert _placeholder(issue) == (
        "- **Conversation Summary (compat1)**: `gpt-5-nano` → `gpt-6-luna` (2026-12-11)"
    )


@pytest.mark.asyncio
async def test_hedged_and_certain_lists_are_separate_issues(
    hass: HomeAssistant,
) -> None:
    """Ignoring the hedged notice must not hide a certain one, or the reverse."""
    features = _features(
        _feature("conversation", "openai1", "gpt-5"),
        _feature("conversation_summary", "compat1", "gpt-5-nano"),
    )
    with _at(GPT5):
        async_sync_retired_model_issue(hass, ENTRY_ID, features, PROVIDERS)

    assert set(_ids(hass)) == {
        _error(GPT5),
        _name(ISSUE_RETIRED_OPENAI_MODEL_PROXY, GPT5, ENTRY_ID),
    }
    with _at(GPT5):
        async_clear_retired_model_issue(hass, ENTRY_ID)
    assert _ids(hass) == {}


def test_proxy_ids_parse() -> None:
    use = retired_proxy_uses(
        _features(_feature("conversation", "compat1", "gpt-5")), PROVIDERS
    )
    an_id = issue_id(ISSUE_RETIRED_OPENAI_MODEL_PROXY, GPT5, ENTRY_ID, use)
    assert parse_issue_id(an_id) == (
        ISSUE_RETIRED_OPENAI_MODEL_PROXY,
        "20261211",
        ENTRY_ID,
    )


def test_a_local_tts_provider_at_openai_is_openai() -> None:
    """Local elsewhere may alias tts-1 to its own voice; at OpenAI it is OpenAI."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        subentries_data=cast(
            "Any",
            [
                _tts_subentry(
                    "t1",
                    "Local at OpenAI",
                    {
                        "provider_type": "local",
                        "settings": {"base_url": "https://api.openai.com/v1"},
                        "model": {"model_name": "tts-1-hd"},
                    },
                ),
                _tts_subentry(
                    "t2",
                    "Local at OpenAI, no model",
                    {
                        "provider_type": "local",
                        "settings": {"base_url": "https://api.openai.com/v1"},
                    },
                ),
                _tts_subentry(
                    "t3",
                    "openedai-speech",
                    {
                        "provider_type": "local",
                        "settings": {"base_url": "http://speech.lan:8000/v1"},
                        "model": {"model_name": "tts-1"},
                    },
                ),
            ],
        ),
    )
    assert saved_tts_models(entry) == [("Local at OpenAI", "tts-1-hd")]


def _with_settings(
    provider: ModelProviderConfig, **settings: object
) -> ModelProviderConfig:
    return ModelProviderConfig(
        entry_id=provider.entry_id,
        name=provider.name,
        provider_type=provider.provider_type,
        capabilities=set(provider.capabilities),
        data={"settings": {**provider.data["settings"], **settings}},
    )


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ("openai/gpt-5", [("Conversation ↪ router", "openai/gpt-5")]),
        ("gpt-6-luna", []),
        ("   ", []),  # blank: the compatible default, left out of the hedged list
        (42, []),
    ],
)
def test_a_proxy_fallback_runs_its_stored_model(
    stored: object, expected: list[tuple[str, str]]
) -> None:
    """Setup's _fallback_model_name: the stored {category}_model, else the default."""
    router = _with_settings(
        _provider("router", "openai_compatible", "http://litellm.lan:4000/v1"),
        chat_model=stored,
    )
    feature = _feature("conversation", "ollama1", "qwen3.8")
    feature.fallback_provider_ids = ["router"]
    providers = {"ollama1": _provider("ollama1", "ollama"), "router": router}
    uses = retired_proxy_uses(_features(feature), providers)
    assert [(u.feature, u.model) for u in uses] == expected


def test_two_fallbacks_with_one_name_are_two_lines() -> None:
    """A second affected provider must change the list, so an Ignore cannot hide it."""
    one = _provider(
        "compat-a", "openai_compatible", "https://api.openai.com/v1", CHAT_ONLY
    )
    two = _provider(
        "compat-b", "openai_compatible", "https://api.openai.com/v1", CHAT_ONLY
    )
    one = ModelProviderConfig(**{**one.__dict__, "name": "OpenAI Compatible"})
    two = ModelProviderConfig(**{**two.__dict__, "name": "OpenAI Compatible"})
    feature = _feature("conversation", "ollama1", "qwen3.8")
    feature.fallback_provider_ids = ["compat-a"]
    providers = {"ollama1": _provider("ollama1", "ollama"), "compat-a": one}
    lines_one = retired_compatible_uses(_features(feature), providers)
    feature.fallback_provider_ids = ["compat-a", "compat-b"]
    lines_two = retired_compatible_uses(
        _features(feature), {**providers, "compat-b": two}
    )
    assert len(lines_one) == 1
    assert len(lines_two) == 2
    assert issue_id(
        ISSUE_RETIRED_OPENAI_COMPATIBLE_MODEL, GPT4O, ENTRY_ID, lines_one
    ) != (issue_id(ISSUE_RETIRED_OPENAI_COMPATIBLE_MODEL, GPT4O, ENTRY_ID, lines_two))


def test_a_shared_fallback_is_one_line_per_feature_name() -> None:
    """Two features of one category share a name, and their fallback one line."""
    first = _feature("conversation", "ollama1", "qwen3.8")
    second = _feature("conversation", "ollama2", "qwen3.8")
    first.fallback_provider_ids = ["compat-openai", "compat-openai"]
    second.fallback_provider_ids = ["compat-openai"]
    providers = {
        "ollama1": _provider("ollama1", "ollama"),
        "ollama2": _provider("ollama2", "ollama"),
        "compat-openai": COMPAT_AT_OPENAI,
    }
    uses = retired_compatible_uses(_features(first, second), providers)
    assert [u.feature for u in uses] == ["Conversation ↪ compat-openai"]


def test_a_compatible_provider_without_a_url_runs_nothing() -> None:
    """Setup builds no client without a base URL, so nothing is reported."""
    bare = _provider("bare", "openai_compatible")
    features = _features(_feature("conversation", "bare", "gpt-5"))
    assert retired_proxy_uses(features, {"bare": bare}) == []
    assert retired_compatible_uses(features, {"bare": bare}) == []


def test_embedding_fallbacks_are_split_as_setup_splits_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the embedding chain's kept members run; the others are left out."""
    monkeypatch.setitem(
        RETIRED_OPENAI_MODELS,
        "text-embedding-3-small",
        RETIRED_OPENAI_MODELS["gpt-4o"],
    )
    embedding = frozenset({"embedding"})
    head = _provider(
        "compat-head", "openai_compatible", "https://api.openai.com/v1", embedding
    )
    ollama = _provider("ollama1", "ollama", capabilities=embedding)
    behind = _provider(
        "compat-fb", "openai_compatible", "https://api.openai.com/v1", embedding
    )
    on_compat = _feature("embedding", "compat-head", None)
    on_compat.fallback_provider_ids = ["compat-fb"]
    uses = retired_compatible_uses(
        _features(on_compat), {"compat-head": head, "compat-fb": behind}
    )
    # A compatible fallback is left out of an embedding chain (#751).
    assert [u.feature for u in uses] == ["Embeddings (compat-head)"]
    on_ollama = _feature("embedding", "ollama1", None)
    on_ollama.fallback_provider_ids = ["compat-fb"]
    assert (
        retired_compatible_uses(
            _features(on_ollama), {"ollama1": ollama, "compat-fb": behind}
        )
        == []
    )


@pytest.mark.parametrize(
    ("order", "expected"),
    [
        (
            ("compat-openai", "openai1"),
            [("Conversation Summary (compat-openai)", "gpt-4o")],
        ),
        (
            ("openai1", "compat-openai"),
            [("Conversation Summary ↪ compat-openai", "gpt-4o")],
        ),
    ],
)
def test_an_optional_feature_turned_off_still_runs_a_model(
    order: tuple[str, str], expected: list[tuple[str, str]]
) -> None:
    """Summarization runs without its feature subentry, on the provider setup picks."""
    compat = _provider(
        "compat-openai", "openai_compatible", "https://api.openai.com/v1"
    )
    all_providers = {"openai1": _provider("openai1", "openai"), "compat-openai": compat}
    providers = {key: all_providers[key] for key in order}
    features = _features(
        _feature("conversation", "openai1", "gpt-6-luna"),
        _feature("camera_image_analysis", "openai1", "gpt-6-luna"),
    )
    uses = retired_compatible_uses(features, providers)
    assert [(u.feature, u.model) for u in uses] == expected


def test_the_compatible_default_is_left_out_in_any_case() -> None:
    router = _provider("router", "openai_compatible", "http://litellm.lan:4000/v1")
    features = _features(_feature("conversation", "router", "GPT-4o"))
    assert retired_proxy_uses(features, {"router": router}) == []
