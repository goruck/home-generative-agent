# ruff: noqa: S101
"""
Tests for the repair issue on a feature that runs a retired OpenAI model.

Setup saves the default model into each feature, so an install made before
#1108 still runs gpt-5 / gpt-5-nano after OpenAI shuts them down on
2026-12-11, and nothing says which feature to change (#1110).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import pytest
from homeassistant.helpers import issue_registry as ir
from pytest_homeassistant.common import MockConfigEntry

import custom_components.home_generative_agent as hga_component
from custom_components.home_generative_agent.const import (
    CHAT_MODEL_OPENAI_SUPPORTED,
    CONF_FEATURE_MODEL_NAME,
    DOMAIN,
    SUMMARIZATION_MODEL_OPENAI_SUPPORTED,
    VLM_OPENAI_SUPPORTED,
)
from custom_components.home_generative_agent.core.retired_model_guard import (
    ISSUE_RETIRED_OPENAI_MODEL,
    RETIRED_OPENAI_MODELS,
    async_clear_retired_model_issue,
    async_sync_retired_model_issue,
    retired_model_uses,
    retirement_for,
)
from custom_components.home_generative_agent.core.subentry_types import (
    FeatureConfig,
    ModelProviderConfig,
)

from .test_fallback_setup import _fallback_setup_data, _patch_setup_dependencies

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

ENTRY_ID = "entry-1"
ISSUE_ID = f"{ISSUE_RETIRED_OPENAI_MODEL}_{ENTRY_ID}"
NOW = "custom_components.home_generative_agent.core.retired_model_guard.dt_util.now"


def _provider(entry_id: str, provider_type: str) -> ModelProviderConfig:
    return ModelProviderConfig(
        entry_id=entry_id,
        name=entry_id,
        provider_type=cast("Any", provider_type),
        capabilities={"chat", "vlm", "summarization"},
        data={"settings": {}},
    )


PROVIDERS = {
    "openai1": _provider("openai1", "openai"),
    "compat1": _provider("compat1", "openai_compatible"),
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
        fallback_provider_ids=["openai1"],
    )


def _features(*features: FeatureConfig) -> dict[str, FeatureConfig]:
    return {f.entry_id: f for f in features}


def _at(day: dt.date) -> Any:
    return patch(
        NOW, return_value=dt.datetime(day.year, day.month, day.day, 12, tzinfo=dt.UTC)
    )


def _issue(hass: HomeAssistant) -> ir.IssueEntry | None:
    return ir.async_get(hass).async_get_issue(DOMAIN, ISSUE_ID)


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
    ["gpt-6-luna", "gpt-6.1-terra", "gpt-4o", "gpt-4.1", "gpt-5.6-sol", "", None, 5],
)
def test_current_models_are_not_retired(model: object) -> None:
    assert retirement_for(model) is None


def test_every_replacement_is_offered_in_the_openai_lists() -> None:
    """The issue tells the user to pick it, so the dropdown must have it."""
    from typing import get_args  # noqa: PLC0415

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


def test_only_features_on_an_openai_primary_are_reported() -> None:
    """A compatible server or Ollama may serve any name; it is not OpenAI's."""
    uses = retired_model_uses(
        _features(
            _feature("conversation", "openai1", "gpt-5"),
            _feature("camera_image_analysis", "openai1", "gpt-6-luna"),
            _feature("conversation_summary", "compat1", "gpt-5-nano"),
            _feature("sentinel_model", "ollama1", "gpt-5"),
            _feature("embedding", "openai1", None),
        ),
        PROVIDERS,
    )
    assert [(u.feature, u.model) for u in uses] == [("Conversation", "gpt-5")]


@pytest.mark.asyncio
async def test_before_the_shutdown_the_issue_is_a_warning(
    hass: HomeAssistant,
) -> None:
    features = _features(
        _feature("conversation", "openai1", "gpt-5"),
        _feature("camera_image_analysis", "openai1", "gpt-5-nano"),
    )
    with _at(dt.date(2026, 12, 1)):
        async_sync_retired_model_issue(hass, ENTRY_ID, features, PROVIDERS)

    issue = _issue(hass)
    assert issue is not None
    assert issue.severity == ir.IssueSeverity.WARNING
    assert issue.translation_key == ISSUE_RETIRED_OPENAI_MODEL
    assert issue.translation_placeholders == {
        "features": (
            "- **Conversation**: `gpt-5` → `gpt-6.1-sol` (2026-12-11)\n"
            "- **Camera Image Analysis**: `gpt-5-nano` → `gpt-6-luna` (2026-12-11)"
        )
    }


@pytest.mark.asyncio
async def test_on_the_shutdown_day_the_issue_is_an_error(
    hass: HomeAssistant,
) -> None:
    features = _features(_feature("conversation", "openai1", "gpt-5"))
    with _at(dt.date(2026, 12, 11)):
        async_sync_retired_model_issue(hass, ENTRY_ID, features, PROVIDERS)

    issue = _issue(hass)
    assert issue is not None
    assert issue.severity == ir.IssueSeverity.ERROR


@pytest.mark.asyncio
async def test_switching_the_model_clears_the_issue(hass: HomeAssistant) -> None:
    with _at(dt.date(2026, 12, 1)):
        async_sync_retired_model_issue(
            hass,
            ENTRY_ID,
            _features(_feature("conversation", "openai1", "gpt-5")),
            PROVIDERS,
        )
        assert _issue(hass) is not None

        async_sync_retired_model_issue(
            hass,
            ENTRY_ID,
            _features(_feature("conversation", "openai1", "gpt-6.1-sol")),
            PROVIDERS,
        )

    assert _issue(hass) is None


@pytest.mark.asyncio
async def test_unload_drops_the_issue(hass: HomeAssistant) -> None:
    with _at(dt.date(2026, 12, 1)):
        async_sync_retired_model_issue(
            hass,
            ENTRY_ID,
            _features(_feature("conversation", "openai1", "gpt-5")),
            PROVIDERS,
        )

    async_clear_retired_model_issue(hass, ENTRY_ID)

    assert _issue(hass) is None


@pytest.mark.parametrize(
    "name",
    [
        "strings.json",
        "translations/en.json",
        "translations/cs.json",
        "translations/zh-Hans.json",
    ],
)
def test_the_issue_has_a_title_and_description(name: str) -> None:
    """A translation_key with no strings shows an empty repair card."""
    root = Path(__file__).parents[3] / "custom_components" / DOMAIN
    issues = json.loads((root / name).read_text(encoding="utf-8"))["issues"]
    entry = issues[ISSUE_RETIRED_OPENAI_MODEL]
    assert entry["title"]
    assert "{features}" in entry["description"]


@pytest.mark.asyncio
async def test_setup_reports_a_feature_on_a_retired_model(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setup raises the issue, and unload drops it until the next setup."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(
        hga_component,
        "resolve_feature_configs",
        lambda *_args: _features(_feature("conversation", "openai1", "gpt-5")),
    )
    issue_id = f"{ISSUE_RETIRED_OPENAI_MODEL}_{entry.entry_id}"

    with _at(dt.date(2026, 12, 1)):
        assert await cast("Any", hga_component).async_setup_entry(hass, entry)
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue_id) is not None

    assert await cast("Any", hga_component).async_unload_entry(hass, entry) is True
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue_id) is None
