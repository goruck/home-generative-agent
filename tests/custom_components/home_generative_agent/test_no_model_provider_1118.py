# ruff: noqa: S101
"""An entry with no Model Provider runs nothing and says so (#1118 item 3)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import pytest
from homeassistant.config_entries import ConfigEntryDisabler, ConfigSubentryData
from homeassistant.helpers import issue_registry as ir
from pytest_homeassistant.common import MockConfigEntry

import custom_components.home_generative_agent as hga_component
from custom_components.home_generative_agent.const import (
    CONF_OLLAMA_URL,
    DOMAIN,
    SUBENTRY_TYPE_FEATURE,
    SUBENTRY_TYPE_MODEL_PROVIDER,
)
from custom_components.home_generative_agent.core.model_provider_guard import (
    ISSUE_MODEL_PROVIDER_NOT_CONFIGURED,
)
from custom_components.home_generative_agent.core.subentry_resolver import (
    resolve_model_provider_configs,
)

from .test_fallback_setup import _fallback_setup_data, _patch_setup_dependencies

_COMPONENT = Path(hga_component.__file__).parent
_NO_PROVIDER_LOG = "No Model Provider is configured"


def _feature(provider_id: str | None) -> ConfigSubentryData:
    return ConfigSubentryData(
        subentry_type=SUBENTRY_TYPE_FEATURE,
        title="Conversation",
        unique_id=None,
        data=MappingProxyType(
            {"feature_type": "conversation", "model_provider_id": provider_id}
        ),
    )


def _issue(hass: Any, entry_id: str) -> ir.IssueEntry | None:
    return ir.async_get(hass).async_get_issue(
        DOMAIN, f"{ISSUE_MODEL_PROVIDER_NOT_CONFIGURED}_{entry_id}"
    )


def _prepare(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    *,
    subentries: list[ConfigSubentryData] | None = None,
    providers: bool = False,
) -> tuple[MockConfigEntry, list[str]]:
    """Return an entry set up through the harness, and the Ollama URLs probed."""
    entry = MockConfigEntry(domain=DOMAIN, data={}, subentries_data=subentries or [])
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    if not providers:
        data.providers = {}
        data.fallback_chains = {}
        data.deployments = {}
        data.options = {}
    _patch_setup_dependencies(hass, monkeypatch, data)
    probed: list[str] = []

    async def _probe(_hass: Any, url: str, **_kwargs: Any) -> bool:
        probed.append(url)
        return True

    monkeypatch.setattr(hga_component, "ollama_healthy", _probe)
    return entry, probed


def test_legacy_options_give_no_provider_at_runtime() -> None:
    """The default Ollama server is not built for an entry with no provider."""
    entry = MockConfigEntry(
        domain=DOMAIN, data={}, options={CONF_OLLAMA_URL: "http://ollama:11434"}
    )

    assert resolve_model_provider_configs(entry, entry.options) == {}


def test_a_provider_subentry_is_returned() -> None:
    """Subentries are still the providers."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={},
        subentries_data=[
            ConfigSubentryData(
                subentry_type=SUBENTRY_TYPE_MODEL_PROVIDER,
                title="Ollama",
                unique_id=None,
                data=MappingProxyType(
                    {
                        "provider_type": "ollama",
                        "capabilities": ["chat"],
                        "settings": {"base_url": "http://ollama:11434"},
                    }
                ),
            )
        ],
    )

    providers = resolve_model_provider_configs(entry, {})

    assert [p.provider_type for p in providers.values()] == ["ollama"]


@pytest.mark.asyncio
async def test_new_entry_probes_nothing_and_raises_the_issue(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A new entry: no default-URL probe, the Repairs notice, a log warning."""
    entry, probed = _prepare(hass, monkeypatch, subentries=[_feature(None)])

    assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True

    assert probed == []
    assert _issue(hass, entry.entry_id) is not None
    records = [r for r in caplog.records if _NO_PROVIDER_LOG in r.message]
    assert [r.levelno for r in records] == [logging.WARNING]


@pytest.mark.asyncio
async def test_deleted_last_provider_raises_the_issue_and_probes_nothing(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A feature still names the deleted provider: error notice and a warning."""
    entry, probed = _prepare(hass, monkeypatch, subentries=[_feature("gone")])

    assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True

    assert probed == []
    issue = _issue(hass, entry.entry_id)
    assert issue is not None
    assert issue.severity is ir.IssueSeverity.ERROR
    assert issue.translation_key == ISSUE_MODEL_PROVIDER_NOT_CONFIGURED
    records = [r for r in caplog.records if _NO_PROVIDER_LOG in r.message]
    assert [r.levelno for r in records] == [logging.WARNING]


@pytest.mark.asyncio
async def test_setup_with_a_provider_clears_the_issue_and_unload_drops_it(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adding a provider and reloading clears it."""
    entry, probed = _prepare(hass, monkeypatch, providers=True)
    cast("Any", hga_component).async_sync_model_provider_issue(
        hass, entry.entry_id, provider_missing=True
    )
    assert _issue(hass, entry.entry_id) is not None

    assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True

    assert probed  # a configured server is still checked
    assert _issue(hass, entry.entry_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("disabled_by", "kept"), [(None, True), (ConfigEntryDisabler.USER, False)]
)
async def test_unload_keeps_the_notice_unless_disabled(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    disabled_by: ConfigEntryDisabler | None,
    kept: bool,  # noqa: FBT001
) -> None:
    """A reload keeps the notice, so an Ignore on it survives the reload."""
    entry, _probed = _prepare(hass, monkeypatch)
    assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True
    assert _issue(hass, entry.entry_id) is not None
    object.__setattr__(entry, "disabled_by", disabled_by)

    assert await cast("Any", hga_component).async_unload_entry(hass, entry) is True

    assert (_issue(hass, entry.entry_id) is not None) is kept


@pytest.mark.asyncio
async def test_removing_the_entry_drops_the_notice(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Removal clears it: the id is keyed by an entry that no longer exists."""
    entry, _probed = _prepare(hass, monkeypatch)
    assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True

    await cast("Any", hga_component).async_remove_entry(hass, entry)

    assert _issue(hass, entry.entry_id) is None


@pytest.mark.parametrize(
    "path",
    [
        "strings.json",
        "translations/en.json",
        "translations/cs.json",
        "translations/zh-Hans.json",
    ],
)
def test_the_notice_has_its_text(path: str) -> None:
    """The Repairs text exists wherever the database one does."""
    issues = json.loads((_COMPONENT / path).read_text(encoding="utf-8"))["issues"]

    block = issues[ISSUE_MODEL_PROVIDER_NOT_CONFIGURED]
    assert block["title"]
    assert "Model Provider" in block["description"]
