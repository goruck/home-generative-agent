# ruff: noqa: S101
"""A feature whose local provider was deleted does not move to a cloud one (#1216)."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import pytest
from homeassistant.config_entries import ConfigSubentryDataWithId
from homeassistant.helpers import issue_registry as ir
from pytest_homeassistant.common import MockConfigEntry

import custom_components.home_generative_agent as hga_component
from custom_components.home_generative_agent.const import (
    CONF_CHAT_MODEL_PROVIDER,
    CONF_FEATURE_PROVIDER_DEPLOYMENT,
    DOMAIN,
    SUBENTRY_TYPE_FEATURE,
    SUBENTRY_TYPE_MODEL_PROVIDER,
)
from custom_components.home_generative_agent.core.model_provider_guard import (
    ISSUE_FEATURE_HELD_LOCAL,
)
from custom_components.home_generative_agent.core.subentry_resolver import (
    build_model_deployments,
    held_local_features,
    resolve_fallback_chains,
    resolve_model_provider_configs,
    resolve_runtime_options,
)
from custom_components.home_generative_agent.core.subentry_types import FeatureConfig

from .test_fallback_setup import _fallback_setup_data, _patch_setup_dependencies

_COMPONENT = Path(str(hga_component.__file__)).parent
_ALL = ["chat", "vlm", "summarization", "embedding", "sentinel"]


def _provider(
    sid: str, ptype: str, deployment: str, capabilities: list[str] | None = None
) -> ConfigSubentryDataWithId:
    settings = (
        {"base_url": f"http://{sid}:11434"}
        if ptype == "ollama"
        else {"api_key": f"key-{sid}"}
    )
    return ConfigSubentryDataWithId(
        subentry_id=sid,
        subentry_type=SUBENTRY_TYPE_MODEL_PROVIDER,
        title=sid,
        unique_id=None,
        data=MappingProxyType(
            {
                "provider_type": ptype,
                "deployment": deployment,
                "capabilities": capabilities or _ALL,
                "settings": settings,
            }
        ),
    )


def _feature(
    feature_type: str,
    provider_id: str | None,
    *,
    was: str | None = None,
    fallbacks: list[str] | None = None,
) -> ConfigSubentryDataWithId:
    data: dict[str, Any] = {
        "feature_type": feature_type,
        "model_provider_id": provider_id,
    }
    if was is not None:
        data[CONF_FEATURE_PROVIDER_DEPLOYMENT] = was
    if fallbacks:
        data["fallback_provider_ids"] = fallbacks
    return ConfigSubentryDataWithId(
        subentry_id=f"feat_{feature_type}",
        subentry_type=SUBENTRY_TYPE_FEATURE,
        title=feature_type,
        unique_id=None,
        data=MappingProxyType(data),
    )


def _entry(*subentries: ConfigSubentryDataWithId) -> MockConfigEntry:
    return MockConfigEntry(domain=DOMAIN, data={}, subentries_data=list(subentries))


def _resolved(entry: MockConfigEntry) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Return {category: provider id} and {category: [chain ids]}."""
    providers = resolve_model_provider_configs(entry, {})
    chains = resolve_fallback_chains(entry, providers, {})
    return (
        {cat: chain[0].entry_id for cat, chain in chains.items()},
        {cat: [p.entry_id for p in chain] for cat, chain in chains.items()},
    )


def test_local_feature_does_not_move_to_the_only_cloud_provider(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Conversation ran on a deleted local provider; only OpenAI is left."""
    entry = _entry(
        _provider("cloud", "openai", "cloud"),
        _feature("conversation", "gone", was="edge"),
    )

    with caplog.at_level("WARNING"):
        options = resolve_runtime_options(entry)
    heads, _chains = _resolved(entry)
    providers = resolve_model_provider_configs(entry, {})

    assert "chat" not in heads
    assert "chat" not in build_model_deployments(entry, providers, {})
    assert options.get("chat_model_provider") != "openai"
    # The other categories have no feature of their own: still automatic.
    assert heads["vlm"] == "cloud"
    assert list(held_local_features(entry)) == ["chat"]
    moved = [r.getMessage() for r in caplog.records if "conversation" in r.message]
    assert len(moved) == 1, moved
    assert "is not moved to a cloud provider on its own" in moved[0]


def test_local_feature_moves_to_another_local_provider_without_cloud_behind() -> None:
    """Another local provider takes over, and no cloud one is its fallback."""
    entry = _entry(
        _provider("cloud", "openai", "cloud"),
        _provider("local2", "ollama", "edge"),
        _feature("conversation", "gone", was="edge"),
    )

    heads, chains = _resolved(entry)

    assert heads["chat"] == "local2"
    assert chains["chat"] == ["local2"]
    assert held_local_features(entry) == {}


def test_a_ranked_cloud_fallback_is_the_users_choice() -> None:
    """Case 1 of the issue: the user's own ranking still applies."""
    entry = _entry(
        _provider("cloud", "openai", "cloud"),
        _feature("conversation", "gone", was="edge", fallbacks=["cloud"]),
    )

    heads, _chains = _resolved(entry)

    assert heads["chat"] == "cloud"
    assert held_local_features(entry) == {}


@pytest.mark.parametrize("was", ["cloud", None])
def test_cloud_or_unrecorded_provider_still_moves(was: str | None) -> None:
    """A deleted cloud provider, or one with no record, moves as before."""
    entry = _entry(
        _provider("cloud", "openai", "cloud"),
        _feature("conversation", "gone", was=was),
    )

    heads, _chains = _resolved(entry)

    assert heads["chat"] == "cloud"
    assert held_local_features(entry) == {}


def test_embeddings_do_not_ride_along_with_a_cloud_conversation() -> None:
    """The embedding feature's local provider was deleted; chat is on OpenAI."""
    entry = _entry(
        _provider("cloud", "openai", "cloud"),
        _feature("conversation", "cloud", was="cloud"),
        _feature("embedding", "gone", was="edge"),
    )

    heads, _chains = _resolved(entry)

    assert heads["chat"] == "cloud"
    assert "embedding" not in heads
    assert list(held_local_features(entry)) == ["embedding"]


def test_a_category_no_provider_can_serve_is_not_listed() -> None:
    """Nowhere it could have moved to: not this notice's case."""
    entry = _entry(
        _provider("cloud", "openai", "cloud", ["vlm"]),
        _feature("conversation", "gone", was="edge"),
    )

    heads, _chains = _resolved(entry)

    assert "chat" not in heads
    assert held_local_features(entry) == {}


def test_no_provider_left_is_the_no_provider_notice() -> None:
    """With every provider gone the other notice says what to do."""
    entry = _entry(_feature("conversation", "gone", was="edge"))

    assert held_local_features(entry) == {}


@pytest.mark.parametrize(
    ("chat_provider", "chat_fallbacks", "held"),
    [
        ("cloud", None, True),
        ("local2", None, False),
        ("local2", ["cloud"], True),
    ],
)
def test_sentinel_is_held_when_conversation_can_reach_a_cloud_provider(
    chat_provider: str,
    chat_fallbacks: list[str] | None,
    held: bool,  # noqa: FBT001
) -> None:
    """Without a provider Sentinel runs on Conversation, fallbacks included."""
    entry = _entry(
        _provider("cloud", "openai", "cloud"),
        _provider("local2", "ollama", "edge"),
        _feature(
            "conversation",
            chat_provider,
            was="cloud" if chat_provider == "cloud" else "edge",
            fallbacks=chat_fallbacks,
        ),
        _feature("sentinel_model", "gone", was="edge"),
    )

    heads, _chains = _resolved(entry)

    assert "sentinel" not in heads
    assert ("sentinel" in held_local_features(entry)) is held


def test_sentinel_is_held_with_a_held_conversation() -> None:
    """Both ran on the deleted local provider."""
    entry = _entry(
        _provider("cloud", "openai", "cloud"),
        _feature("conversation", "gone", was="edge"),
        _feature("sentinel_model", "gone", was="edge"),
    )

    assert set(held_local_features(entry)) == {"chat", "sentinel"}


@pytest.mark.parametrize(("cloud_left", "lines"), [(True, 0), (False, 1)])
def test_a_held_sentinel_is_not_said_to_run_on_conversation(
    caplog: pytest.LogCaptureFixture,
    cloud_left: bool,  # noqa: FBT001
    lines: int,
) -> None:
    """Setup logs that a held Sentinel is off; the resolver said the opposite."""
    entry = _entry(
        _provider(
            "other", *(("openai", "cloud") if cloud_left else ("ollama", "edge"))
        ),
        _feature("conversation", "other", was="cloud" if cloud_left else "edge"),
        _feature("sentinel_model", "gone", was="edge"),
    )

    with caplog.at_level("WARNING"):
        resolve_runtime_options(cast("Any", entry))

    said = [r for r in caplog.records if "runs on the Conversation" in r.getMessage()]
    assert len(said) == lines


def _issues(hass: Any, entry_id: str) -> list[ir.IssueEntry]:
    prefix = f"{ISSUE_FEATURE_HELD_LOCAL}_{entry_id}_"
    return [
        issue
        for (domain, issue_id), issue in ir.async_get(hass).issues.items()
        if domain == DOMAIN and issue_id.startswith(prefix)
    ]


def _held(*feature_types: str) -> dict[str, FeatureConfig]:
    categories = {
        "conversation": "chat",
        "camera_image_analysis": "vlm",
        "conversation_summary": "summarization",
        "embedding": "embedding",
        "sentinel_model": "sentinel",
    }
    return {
        categories[feature_type]: FeatureConfig(
            entry_id=f"feat_{feature_type}",
            name=feature_type,
            feature_type=feature_type,
            model_provider_id="gone",
            model={},
            config={},
            provider_deployment="edge",
        )
        for feature_type in feature_types
    }


@pytest.mark.asyncio
async def test_setup_builds_no_model_for_a_held_feature_and_raises_the_issue(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Held features run nothing, though an Ollama server answers at the default.

    The harness answers every Ollama health check, and with no chain the
    options name no provider for the held categories, so setup would build
    them on the options' Ollama URL.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    held = ("chat", "vlm", "summarization", "embedding")
    for category in held:
        data.fallback_chains.pop(category)
        data.deployments.pop(category)
    for key in [k for k in data.options if k.endswith("_provider")]:
        data.options.pop(key)
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(
        hga_component,
        "held_local_features",
        lambda _entry: _held(
            "conversation",
            "camera_image_analysis",
            "conversation_summary",
            "embedding",
        ),
    )

    with caplog.at_level("INFO"):
        assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True

    assert (
        "chat=none, vlm=none, summarization=none, sentinel=none. embeddings=none."
        in caplog.text
    )
    runtime = entry.runtime_data
    assert runtime.chat_has_provider is False
    assert isinstance(runtime.chat_model, hga_component.NullChat)
    assert isinstance(runtime.vision_model, hga_component.NullChat)
    assert isinstance(runtime.summarization_model, hga_component.NullChat)
    (issue,) = _issues(hass, entry.entry_id)
    assert issue.severity is ir.IssueSeverity.ERROR
    assert issue.translation_placeholders == {
        "features": (
            "Conversation, Camera Image Analysis, Conversation Summary, Embeddings"
        )
    }


@pytest.mark.asyncio
async def test_a_category_nothing_serves_runs_nothing_and_counts_tokens_locally(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    No chain means no model, held or not, and no remote token count.

    Pre-subentry settings can still name Gemini for chat: the conversation
    graph would count tokens with it before it called the placeholder.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.fallback_chains.pop("chat")
    data.deployments.pop("chat")
    data.options[CONF_CHAT_MODEL_PROVIDER] = "gemini"
    _patch_setup_dependencies(hass, monkeypatch, data)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True

    assert isinstance(entry.runtime_data.chat_model, hga_component.NullChat)
    assert entry.runtime_data.options[CONF_CHAT_MODEL_PROVIDER] == "ollama"
    assert _issues(hass, entry.entry_id) == []


@pytest.mark.asyncio
async def test_setup_clears_the_issue_once_nothing_is_held(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user gave the feature a provider: the reload drops the notice."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    _patch_setup_dependencies(hass, monkeypatch, _fallback_setup_data())
    cast("Any", hga_component).async_sync_feature_held_local_issue(
        hass, entry.entry_id, features={"conversation": "Conversation"}
    )
    assert len(_issues(hass, entry.entry_id)) == 1

    assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True

    assert _issues(hass, entry.entry_id) == []
    assert not isinstance(entry.runtime_data.chat_model, hga_component.NullChat)


@pytest.mark.asyncio
async def test_an_ignored_notice_does_not_hide_the_next_feature_to_stop(
    hass: Any,
) -> None:
    """The same set keeps its Ignore; a new set is a new notice."""
    sync = cast("Any", hga_component).async_sync_feature_held_local_issue
    sync(hass, "e1", features={"conversation": "Conversation"})
    (first,) = _issues(hass, "e1")
    ir.async_get(hass).async_ignore(DOMAIN, first.issue_id, ignore=True)

    sync(hass, "e1", features={"conversation": "Conversation"})
    (again,) = _issues(hass, "e1")
    assert again.dismissed_version is not None

    sync(
        hass,
        "e1",
        features={"conversation": "Conversation", "embedding": "Embeddings"},
    )
    (wider,) = _issues(hass, "e1")
    assert wider.dismissed_version is None
    assert wider.translation_placeholders == {"features": "Conversation, Embeddings"}

    cast("Any", hga_component).async_clear_feature_held_local_issue(hass, "e1")
    assert _issues(hass, "e1") == []


@pytest.mark.asyncio
async def test_setup_records_each_features_provider_deployment(hass: Any) -> None:
    """Written while the provider exists, kept once it is gone."""
    entry = _entry(
        _provider("local", "ollama", "edge"),
        _provider("cloud", "openai", "cloud"),
        _feature("conversation", "local"),
        _feature("camera_image_analysis", "cloud", was="edge"),
        _feature("conversation_summary", "gone", was="edge"),
        _feature("embedding", None),
    )
    entry.add_to_hass(hass)

    cast("Any", hga_component)._remember_feature_provider_deployments(hass, entry)

    recorded = {
        s.data["feature_type"]: s.data.get(CONF_FEATURE_PROVIDER_DEPLOYMENT)
        for s in entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_FEATURE
    }
    assert recorded == {
        "conversation": "edge",
        "camera_image_analysis": "cloud",
        "conversation_summary": "edge",
        "embedding": None,
    }


@pytest.mark.parametrize(
    "name", ["strings.json", "translations/en.json", "translations/cs.json"]
)
def test_the_issue_text_names_the_features(name: str) -> None:
    """Each translation carries the placeholder the issue is raised with."""
    issues = json.loads((_COMPONENT / name).read_text(encoding="utf-8"))["issues"]

    assert "{features}" in issues[ISSUE_FEATURE_HELD_LOCAL]["description"]
