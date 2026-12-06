# ruff: noqa: S101
"""Embeddings keep-alive setting and the cold-load room in the call limit (#1151)."""

from __future__ import annotations

from typing import Any, cast

import pytest
from pytest_homeassistant.common import MockConfigEntry

import custom_components.home_generative_agent as hga_component
from custom_components.home_generative_agent.const import (
    CONF_EMBEDDING_MODEL_PROVIDER,
    CONF_FEATURE_MODEL_CONTEXT_SIZE,
    CONF_FEATURE_MODEL_KEEPALIVE,
    CONF_OLLAMA_EMBEDDING_KEEPALIVE,
    DOMAIN,
    KEEPALIVE_SENTINEL,
)
from custom_components.home_generative_agent.core import fallback as fallback_module
from custom_components.home_generative_agent.core.subentry_resolver import (
    _apply_feature_model_to_options,
)
from custom_components.home_generative_agent.core.utils import configured_ollama_urls
from custom_components.home_generative_agent.flows import feature_subentry_flow

from .test_fallback_setup import (
    FakeEmbeddings,
    _capture_recheck,
    _fallback_setup_data,
    _patch_setup_dependencies,
    _second_ollama,
)

FALLBACK_URL = "http://ollama-fallback:11434"


def test_a_cold_load_has_a_minute() -> None:
    """A 22 s load ran past 30 s right after a restart; the limit is a minute."""
    assert fallback_module.EMBEDDING_CALL_TIMEOUT_S == 60.0
    assert fallback_module._embedding_timeout(4) == 61.0


@pytest.mark.parametrize(
    "defaults",
    [
        feature_subentry_flow._default_model_data,
        cast("Any", hga_component)._default_model_data,
    ],
)
@pytest.mark.parametrize(
    "provider_type", ["ollama", "openai", "gemini", "openai_compatible"]
)
def test_a_new_embeddings_feature_stores_no_keepalive(
    defaults: Any, provider_type: str
) -> None:
    """Nothing is sent until someone sets one, on a new install or Basic setup too."""
    model_data = defaults("embedding", provider_type)

    assert CONF_FEATURE_MODEL_KEEPALIVE not in model_data
    assert CONF_FEATURE_MODEL_CONTEXT_SIZE not in model_data


@pytest.mark.parametrize("keepalive", [0, 600, KEEPALIVE_SENTINEL])
def test_the_stored_keepalive_reaches_the_options(keepalive: int) -> None:
    """Zero (unload at once) and -1 (never unload) are values, not unset."""
    options: dict[str, Any] = {}

    _apply_feature_model_to_options(
        options, "embedding", "ollama", {CONF_FEATURE_MODEL_KEEPALIVE: keepalive}
    )

    assert options[CONF_OLLAMA_EMBEDDING_KEEPALIVE] == keepalive


def test_a_feature_saved_before_the_setting_names_no_keepalive() -> None:
    """Nothing stored: the server's own default keeps applying."""
    options: dict[str, Any] = {}

    _apply_feature_model_to_options(options, "embedding", "ollama", {})

    assert CONF_OLLAMA_EMBEDDING_KEEPALIVE not in options


async def _keepalives_at_setup(
    hass: Any, monkeypatch: pytest.MonkeyPatch, keepalive: Any
) -> dict[str, Any]:
    """Set up with a primary and a fallback Ollama server; return each's keep-alive."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_EMBEDDING_MODEL_PROVIDER] = "ollama"
    if keepalive is not None:
        data.options[CONF_OLLAMA_EMBEDDING_KEEPALIVE] = keepalive
    data.providers["ollama1"].data["settings"]["base_url"] = "http://ollama"
    second = _second_ollama(FALLBACK_URL)
    data.providers[second.entry_id] = second
    data.fallback_chains["embedding"] = [data.providers["ollama1"], second]
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    seen: dict[str, Any] = {}

    def _client(*_args: Any, base_url: str, **kwargs: Any) -> Any:
        seen[base_url] = kwargs["keep_alive"]
        return FakeEmbeddings(base_url)

    monkeypatch.setattr(hga_component, "OllamaEmbeddings", _client)
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("keepalive", [0, 600, KEEPALIVE_SENTINEL])
async def test_every_ollama_embedding_server_gets_the_keepalive(
    hass: Any, monkeypatch: pytest.MonkeyPatch, keepalive: int
) -> None:
    """The fallback server embeds with the same model, so it is kept as long."""
    seen = await _keepalives_at_setup(hass, monkeypatch, keepalive)

    assert seen == {"http://ollama": keepalive, FALLBACK_URL: keepalive}


@pytest.mark.asyncio
async def test_without_the_setting_no_keepalive_is_sent(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """None leaves the keep-alive out of the request (the server's default)."""
    seen = await _keepalives_at_setup(hass, monkeypatch, None)

    assert seen == {"http://ollama": None, FALLBACK_URL: None}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "sent"),
    [(300.0, 300), (300.4, 300), (-1.0, -1), (0.0, 0), (-5, -1), (5000, 900)],
)
async def test_a_keepalive_stored_as_a_float_is_sent_whole(
    hass: Any, monkeypatch: pytest.MonkeyPatch, stored: float, sent: int
) -> None:
    """The client refuses 300.5, and a refused client is no embeddings at all."""
    seen = await _keepalives_at_setup(hass, monkeypatch, stored)

    assert seen == {"http://ollama": sent, FALLBACK_URL: sent}
    assert all(type(value) is int for value in seen.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [float("nan"), float("inf"), "300", True])
async def test_a_keepalive_that_is_no_number_of_seconds_is_not_sent(
    hass: Any, monkeypatch: pytest.MonkeyPatch, stored: Any
) -> None:
    """Setup goes on, with the server's own default, rather than fail on it."""
    seen = await _keepalives_at_setup(hass, monkeypatch, stored)

    assert seen == {"http://ollama": None, FALLBACK_URL: None}
