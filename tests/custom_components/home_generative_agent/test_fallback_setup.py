# ruff: noqa: S101
"""Setup-time tests for fallback model wiring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.const import CONF_API_KEY
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import issue_registry as ir
from pytest_homeassistant.common import MockConfigEntry

import custom_components.home_generative_agent as hga_component
from custom_components.home_generative_agent.const import (
    CONF_ANTHROPIC_API_KEY,
    CONF_ANTHROPIC_VLM,
    CONF_CHAT_MODEL_PROVIDER,
    CONF_CHAT_MODEL_TOP_P,
    CONF_EMBEDDING_MODEL_PROVIDER,
    CONF_EXPLAIN_ENABLED,
    CONF_FACE_RECOGNITION,
    CONF_FEATURE_MODEL_TEMPERATURE,
    CONF_GEMINI_API_KEY,
    CONF_GEMINI_CHAT_MODEL,
    CONF_NOTIFY_SERVICE,
    CONF_OLLAMA_CHAT_CONTEXT_SIZE,
    CONF_OLLAMA_CHAT_KEEPALIVE,
    CONF_OLLAMA_CHAT_MODEL,
    CONF_OLLAMA_EMBEDDING_MODEL,
    CONF_OLLAMA_EMBEDDING_URL,
    CONF_OLLAMA_SENTINEL_MODEL,
    CONF_OLLAMA_SUMMARIZATION_CONTEXT_SIZE,
    CONF_OLLAMA_SUMMARIZATION_MODEL,
    CONF_OLLAMA_URL,
    CONF_OLLAMA_VLM,
    CONF_OLLAMA_VLM_CONTEXT_SIZE,
    CONF_OPENAI_CHAT_MODEL,
    CONF_OPENAI_COMPATIBLE_API_KEY,
    CONF_OPENAI_COMPATIBLE_BASE_URL,
    CONF_OPENAI_COMPATIBLE_CHAT_MODEL,
    CONF_OPENAI_COMPATIBLE_EMBEDDING_API_KEY,
    CONF_OPENAI_COMPATIBLE_EMBEDDING_URL,
    CONF_OPENAI_COMPATIBLE_SUMMARIZATION_MODEL,
    CONF_OPENAI_COMPATIBLE_VLM,
    CONF_OPENAI_SENTINEL_MODEL,
    CONF_OPENAI_SUMMARIZATION_MODEL,
    CONF_OPENAI_VLM,
    CONF_SENTINEL_DISCOVERY_ENABLED,
    CONF_SENTINEL_ENABLED,
    CONF_SENTINEL_MODEL_PROVIDER,
    CONF_SENTINEL_MODEL_TOP_P,
    CONF_SENTINEL_TRIAGE_ENABLED,
    CONF_SUMMARIZATION_MODEL_PROVIDER,
    CONF_SUMMARIZATION_MODEL_TOP_P,
    CONF_VIDEO_ANALYZER_MODE,
    CONF_VLM_PROVIDER,
    CONF_VLM_TOP_P,
    DOMAIN,
    FORMER_OLLAMA_MODELS,
    GEMINI_3_RECOMMENDED_TEMPERATURE,
    OLLAMA_CATEGORY_URL_KEYS,
    RECOMMENDED_GEMINI_CHAT_MODEL,
    RECOMMENDED_OLLAMA_CHAT_MODEL,
    RECOMMENDED_OLLAMA_CONTEXT_SIZE,
    RECOMMENDED_OPENAI_CHAT_MODEL,
    VIDEO_ANALYZER_MODE_DISABLE,
)
from custom_components.home_generative_agent.core import utils
from custom_components.home_generative_agent.core.embedding_store import (
    EmbeddingsUnavailableError,
    UnavailableEmbeddings,
)
from custom_components.home_generative_agent.core.fallback import (
    FallbackChatModel,
    FallbackEmbeddings,
    FallbackVLM,
)
from custom_components.home_generative_agent.core.subentry_types import (
    ModelProviderConfig,
)
from custom_components.home_generative_agent.core.utils import configured_ollama_urls


class FakeConfiguredModel:
    """Model returned from with_config."""

    def __init__(self, base: FakeRunnable, config: dict[str, Any]) -> None:
        """Initialize fake configured model."""
        self.base = base
        self.config = config

    def bind_tools(self, *_args: Any, **_kwargs: Any) -> FakeConfiguredModel:
        """Return self for bind_tools compatibility."""
        return self


class FakeRunnable:
    """Minimal LangChain runnable stand-in."""

    def __init__(self, name: str) -> None:
        """Initialize fake runnable."""
        self.name = name
        self.configured: list[FakeConfiguredModel] = []

    def configurable_fields(self, **_kwargs: Any) -> FakeRunnable:
        """Return self for configurable_fields compatibility."""
        return self

    def with_config(
        self, config: dict[str, Any] | None = None, **_kwargs: Any
    ) -> FakeConfiguredModel:
        """Record config and return a configured wrapper."""
        configured = FakeConfiguredModel(self, config or {})
        self.configured.append(configured)
        return configured


class FakeEmbeddings:
    """Minimal embeddings stand-in."""

    def __init__(self, name: str) -> None:
        """Initialize fake embeddings."""
        self.name = name

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return deterministic fake embeddings."""
        return [[float(len(text))] for text in texts]

    async def aembed_query(self, text: str) -> list[float]:
        """Return deterministic fake query embedding."""
        return [float(len(text))]


class NoopAsyncStore:
    """Async store stand-in with optional async_load."""

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        """Initialize no-op store."""

    async def async_load(self) -> None:
        """Load no state."""

    async def async_close(self) -> None:
        """Close with no state."""

    def start(self) -> None:
        """Start no background work."""

    def stop(self) -> None:
        """Stop no background work."""

    async def async_initialize(self) -> None:
        """Initialize no state."""


class NoopAsyncEngine:
    """Engine stand-in with async stop."""

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        """Initialize no-op engine."""

    def start(self) -> None:
        """Start no background work."""

    async def stop(self) -> None:
        """Stop no background work."""


class NoopNotifier(NoopAsyncStore):
    """Notifier stand-in."""

    def set_silence_check(self, check: object) -> None:
        """Accept the engine's level-0 check; unused by this stub."""
        del check


class NoopRuleRegistry(NoopAsyncStore):
    """Rule registry stand-in."""

    def list_rules(self) -> list[dict[str, Any]]:
        """Return no rules."""
        return []

    async def async_patch_rule_params(
        self, rule_id: str, params_patch: dict[str, Any]
    ) -> bool:
        _ = (rule_id, params_patch)
        return True


class NoopHttpClient:
    """httpx.Client stand-in."""

    def close(self) -> None:
        """Close no resources."""


def _register_capture_service(
    hass: Any,
    domain: str,
    service: str,
    calls: list[dict[str, Any]],
) -> None:
    """Register a fake service and capture all calls."""

    async def _handler(call: Any) -> None:
        calls.append(
            {
                "domain": domain,
                "service": service,
                "data": dict(call.data),
            }
        )

    hass.services.async_register(domain, service, _handler)


def _only_member(model: Any) -> Any:
    """Return the one provider in a single-provider chain (#828 wraps them too)."""
    assert isinstance(model, (FallbackChatModel, FallbackVLM))
    assert len(model.chain) == 1
    # No breaker on a lone provider: it would only lock it out after recovery.
    assert model.circuit_breaker is None
    return model.chain[0][0]


@dataclass
class FallbackSetupData:
    """Test data for setup fallback wiring."""

    providers: dict[str, ModelProviderConfig]
    options: dict[str, Any]
    fallback_chains: dict[str, list[ModelProviderConfig]]
    deployments: dict[str, str]
    captured_embedding_chain: dict[str, list[tuple[Any, str, str]]]
    # The keyword arguments setup built the embedding chain with (callbacks).
    captured_embedding_kwargs: dict[str, Any] = field(default_factory=dict)
    openai_available: bool = True
    openai_embeddings_available: bool = True


# An Ollama URL behind a basic-auth proxy, with a fake password, for the
# redaction tests. Assembled from parts so the pre-push secret scanner does
# not flag the fake credential.
_URL_WITH_PASSWORD = "http://" + "hga:s3cret" + "@ollama-fallback:11434"


def _fallback_setup_data() -> FallbackSetupData:
    """Return providers/options/chains for fallback setup tests."""
    openai_provider = ModelProviderConfig(
        entry_id="openai1",
        name="OpenAI",
        provider_type="openai",
        capabilities={"chat", "vlm", "summarization", "embedding"},
        data={"settings": {"api_key": "sk-test"}},
        deployment="cloud",
    )
    ollama_provider = ModelProviderConfig(
        entry_id="ollama1",
        name="Ollama",
        provider_type="ollama",
        capabilities={"chat", "vlm", "summarization", "embedding"},
        data={
            "settings": {
                "base_url": "http://ollama",
                "chat_model": "qwen-chat-fallback",
                "vlm_model": "llava-fallback",
                "summarization_model": "qwen-summary-fallback",
                "embedding_model": "nomic-fallback",
            }
        },
        deployment="edge",
    )
    providers = {
        openai_provider.entry_id: openai_provider,
        ollama_provider.entry_id: ollama_provider,
    }
    options: dict[str, Any] = {
        CONF_API_KEY: "sk-test",
        CONF_CHAT_MODEL_PROVIDER: "openai",
        CONF_VLM_PROVIDER: "openai",
        CONF_SUMMARIZATION_MODEL_PROVIDER: "openai",
        CONF_EMBEDDING_MODEL_PROVIDER: "openai",
        CONF_OPENAI_CHAT_MODEL: "gpt-primary-chat",
        CONF_OPENAI_VLM: "gpt-primary-vlm",
        CONF_OPENAI_SUMMARIZATION_MODEL: "gpt-primary-summary",
        CONF_OLLAMA_URL: "http://ollama",
        CONF_OLLAMA_CHAT_MODEL: "qwen-primary-unused",
        CONF_FEATURE_MODEL_TEMPERATURE: 0.2,
        CONF_EXPLAIN_ENABLED: False,
        CONF_SENTINEL_ENABLED: False,
        CONF_SENTINEL_DISCOVERY_ENABLED: False,
        CONF_SENTINEL_TRIAGE_ENABLED: False,
        CONF_FACE_RECOGNITION: False,
        CONF_VIDEO_ANALYZER_MODE: VIDEO_ANALYZER_MODE_DISABLE,
        CONF_NOTIFY_SERVICE: "",
    }
    fallback_chains = {
        "chat": [openai_provider, ollama_provider],
        "vlm": [openai_provider, ollama_provider],
        "summarization": [openai_provider, ollama_provider],
        "embedding": [openai_provider, ollama_provider],
    }
    deployments = {
        "chat": "cloud",
        "vlm": "cloud",
        "summarization": "cloud",
        "embedding": "cloud",
    }
    return FallbackSetupData(
        providers=providers,
        options=options,
        fallback_chains=fallback_chains,
        deployments=deployments,
        captured_embedding_chain={},
    )


async def _async_noop(*_args: Any, **_kwargs: Any) -> None:
    return None


def _patch_setup_dependencies(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    data: FallbackSetupData,
) -> None:
    """Patch setup dependencies so the test only verifies model assembly."""

    async def _healthy(*_args: Any, **_kwargs: Any) -> bool:
        return True

    async def _openai_healthy(*_args: Any, **_kwargs: Any) -> bool:
        return data.openai_available

    async def _unhealthy(*_args: Any, **_kwargs: Any) -> bool:
        return False

    real_fallback_embeddings = FallbackEmbeddings

    def _capture_fallback_embeddings(
        chain: list[tuple[Any, str, str]], *args: Any, **kwargs: Any
    ) -> FallbackEmbeddings:
        data.captured_embedding_chain["chain"] = chain
        data.captured_embedding_kwargs.update(kwargs)
        return real_fallback_embeddings(chain, *args, **kwargs)

    # The options below stand in for saved settings the bare entry lacks.
    monkeypatch.setattr(
        hga_component, "unnamed_ollama_categories", lambda _entry: set()
    )
    monkeypatch.setattr(hga_component, "_register_services", lambda *_args: None)
    monkeypatch.setattr(
        hga_component, "_ensure_default_feature_subentries", lambda *_args: None
    )
    monkeypatch.setattr(
        hga_component, "_assign_first_provider_if_needed", lambda *_args: None
    )
    monkeypatch.setattr(
        hga_component, "resolve_runtime_options", lambda _entry: data.options
    )
    monkeypatch.setattr(
        hga_component, "resolve_model_provider_configs", lambda *_args: data.providers
    )
    monkeypatch.setattr(
        hga_component, "resolve_fallback_chains", lambda *_args: data.fallback_chains
    )
    monkeypatch.setattr(
        hga_component, "build_model_deployments", lambda *_args: data.deployments
    )
    monkeypatch.setattr(hga_component, "build_database_uri_from_entry", lambda _e: None)
    # Tests that switch a database on get a reachable one unless they say
    # otherwise; the real preflight would open a socket (#748).
    monkeypatch.setattr(hga_component, "async_check_database_reachable", _async_noop)
    monkeypatch.setattr(
        hga_component,
        "configured_ollama_urls",
        lambda *_args, **_kwargs: ["http://ollama"],
    )
    monkeypatch.setattr(hga_component, "openai_healthy", _openai_healthy)
    monkeypatch.setattr(hga_component, "ollama_healthy", _healthy)
    monkeypatch.setattr(hga_component, "gemini_healthy", _unhealthy)
    monkeypatch.setattr(hga_component, "openai_compatible_healthy", _unhealthy)
    monkeypatch.setattr(hga_component, "anthropic_healthy", _unhealthy)
    monkeypatch.setattr(
        hga_component,
        "CompatibleChatOpenAI",
        lambda *_args, **_kwargs: FakeRunnable("openai"),
    )
    monkeypatch.setattr(
        hga_component,
        "StatelessReasoningChatOpenAI",
        lambda *_args, **_kwargs: FakeRunnable("openai"),
    )
    monkeypatch.setattr(
        hga_component, "ChatOllama", lambda *_args, **_kwargs: FakeRunnable("ollama")
    )
    monkeypatch.setattr(
        hga_component,
        "OpenAIEmbeddings",
        lambda *_args, **_kwargs: (
            FakeEmbeddings("openai") if data.openai_embeddings_available else None
        ),
    )
    monkeypatch.setattr(
        hga_component,
        "OllamaEmbeddings",
        lambda *_args, **_kwargs: FakeEmbeddings("ollama"),
    )
    monkeypatch.setattr(
        cast("Any", hga_component).httpx,
        "Client",
        lambda *_args, **_kwargs: NoopHttpClient(),
    )
    monkeypatch.setattr(hga_component, "VideoAnalyzer", NoopAsyncStore)
    monkeypatch.setattr(hga_component, "SuppressionManager", NoopAsyncStore)
    monkeypatch.setattr(hga_component, "AuditStore", NoopAsyncStore)
    monkeypatch.setattr(hga_component, "DiscoveryStore", NoopAsyncStore)
    monkeypatch.setattr(hga_component, "ProposalStore", NoopAsyncStore)
    monkeypatch.setattr(hga_component, "RuleRegistry", NoopRuleRegistry)
    monkeypatch.setattr(hga_component, "ActionHandler", NoopAsyncStore)
    monkeypatch.setattr(hga_component, "SentinelNotifier", NoopNotifier)
    monkeypatch.setattr(hga_component, "SentinelEngine", NoopAsyncEngine)
    monkeypatch.setattr(hga_component, "SentinelDiscoveryEngine", NoopAsyncEngine)
    monkeypatch.setattr(
        hga_component, "FallbackEmbeddings", _capture_fallback_embeddings
    )
    monkeypatch.setattr(hga_component, "_log_ollama_server_info", AsyncMock())
    monkeypatch.setattr(
        hass.config_entries,
        "async_forward_entry_setups",
        AsyncMock(return_value=None),
    )


def _other_model_issue(hass: Any, entry_id: str) -> Any:
    return ir.async_get(hass).async_get_issue(
        DOMAIN, f"embedding_fallback_other_model_{entry_id}"
    )


@pytest.mark.asyncio
async def test_setup_configures_fallback_models_and_embedding_chain(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Fallback setup configures category models; embeddings keep one model.

    The Ollama fallback embeds with another model than the OpenAI primary, so
    it is left out of the embedding chain (#751), while chat, VLM and
    summarization still fall back to it.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    _patch_setup_dependencies(hass, monkeypatch, data)

    result = await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert result is True
    chat_model = entry.runtime_data.chat_model
    assert isinstance(chat_model, FallbackChatModel)
    chat_fallback = cast("FakeConfiguredModel", chat_model.chain[1][0])
    assert chat_fallback.base.name == "ollama"
    assert chat_fallback.config["configurable"]["model"] == "qwen-chat-fallback"
    # CHAT_MODEL_MAX_TOKENS is None so the Ollama server applies its own
    # default instead of a hard-coded -2 sentinel (issue #614).
    assert chat_fallback.config["configurable"]["num_predict"] is None

    vision_model = entry.runtime_data.vision_model
    assert isinstance(vision_model, FallbackVLM)
    vlm_fallback = cast("FakeConfiguredModel", vision_model.chain[1][0])
    assert vlm_fallback.config["configurable"]["model"] == "llava-fallback"
    assert vlm_fallback.config["configurable"]["mirostat"] is not None
    # VLM_NUM_PREDICT is None so the Ollama server applies its own default
    # instead of a hard-coded -2 sentinel (issue #614).
    assert vlm_fallback.config["configurable"]["num_predict"] is None

    summarization_model = entry.runtime_data.summarization_model
    assert isinstance(summarization_model, FallbackChatModel)
    summary_fallback = cast("FakeConfiguredModel", summarization_model.chain[1][0])
    assert summary_fallback.config["configurable"]["model"] == "qwen-summary-fallback"
    # SUMMARIZATION_MODEL_PREDICT is None so the Ollama server applies its
    # own default instead of a hard-coded -2 sentinel (issue #614).
    assert summary_fallback.config["configurable"]["num_predict"] is None

    # No fallback in the chain: the primary alone is wrapped too, so its
    # errors are reported without a request header (h11 echoes a rejected key).
    assert len(data.captured_embedding_chain.get("chain", [])) <= 1
    assert "Embedding fallback provider(s) Ollama left out" in caplog.text
    # Picked automatically, not by the user: no repair issue.
    assert not _other_model_issue(hass, entry.entry_id)


@pytest.mark.asyncio
async def test_setup_keeps_embedding_fallbacks_of_the_primarys_type(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second server of the primary's type embeds with its model, so it stays."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_EMBEDDING_MODEL_PROVIDER] = "ollama"
    ollama_provider = data.providers["ollama1"]
    secondary_ollama = ModelProviderConfig(
        entry_id="ollama2",
        name="Ollama Secondary",
        provider_type="ollama",
        capabilities={"embedding"},
        data={"settings": {"base_url": "http://ollama-2"}},
        deployment="edge",
    )
    data.providers[secondary_ollama.entry_id] = secondary_ollama
    data.fallback_chains["embedding"] = [
        ollama_provider,
        data.providers["openai1"],
        secondary_ollama,
    ]
    _patch_setup_dependencies(hass, monkeypatch, data)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    embedding_chain = data.captured_embedding_chain["chain"]
    assert [provider_id for _model, _deployment, provider_id in embedding_chain] == [
        "ollama1",
        "ollama2",
    ]


@pytest.mark.asyncio
async def test_setup_raises_an_issue_for_a_chosen_other_model_fallback(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A fallback the user picked and setup leaves out is named in a repair."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(
        hga_component, "chosen_fallback_ids", lambda *_args: {"ollama1"}
    )

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    issue = _other_model_issue(hass, entry.entry_id)
    assert issue is not None
    assert issue.translation_placeholders == {
        "providers": "Ollama",
        "primary": "OpenAI",
    }
    assert any(
        r.levelname == "WARNING" and "left out" in r.getMessage()
        for r in caplog.records
    )

    # A reload keeps it (and the user's dismissal); setup re-syncs it.
    assert await cast("Any", hga_component).async_unload_entry(hass, entry)
    assert _other_model_issue(hass, entry.entry_id)
    await cast("Any", hga_component).async_remove_entry(hass, entry)
    assert not _other_model_issue(hass, entry.entry_id)


@pytest.mark.parametrize("provider_type", ["openai_compatible", "openai", "gemini"])
@pytest.mark.asyncio
async def test_setup_leaves_out_a_chosen_fallback_of_a_non_ollama_type(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    provider_type: str,
) -> None:
    """
    A second provider of a non-Ollama primary's type is named, not dropped (#853).

    It shared the primary's client, so the chain silently skipped it; it is
    now left out with the repair that says why.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_EMBEDDING_MODEL_PROVIDER] = provider_type

    def _same_type(entry_id: str, name: str, url: str) -> ModelProviderConfig:
        return ModelProviderConfig(
            entry_id=entry_id,
            name=name,
            provider_type=cast("Any", provider_type),
            capabilities={"embedding"},
            data={"settings": {"base_url": url, "api_key": "key"}},
            deployment="cloud",
        )

    primary = _same_type("primary", "Primary Server", "http://embed-a/v1")
    second = _same_type("second", "Second Server", "http://embed-b/v1")
    data.providers.update({primary.entry_id: primary, second.entry_id: second})
    data.fallback_chains["embedding"] = [primary, second]
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "chosen_fallback_ids", lambda *_args: {"second"})
    measured: list[Any] = []

    async def _size_check(*_args: Any, provider: Any, **_kwargs: Any) -> None:
        measured.append(provider)

    monkeypatch.setattr(hga_component, "async_sync_embedding_size_issue", _size_check)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)
    await hass.async_block_till_done()

    # No fallback in the chain: the primary alone is wrapped too, so its
    # errors are reported without a request header (h11 echoes a rejected key).
    assert len(data.captured_embedding_chain.get("chain", [])) <= 1
    issue = _other_model_issue(hass, entry.entry_id)
    assert issue is not None
    assert issue.translation_placeholders == {
        "providers": "Second Server",
        "primary": "Primary Server",
    }
    assert any(
        r.levelname == "WARNING" and "Second Server left out" in r.getMessage()
        for r in caplog.records
    )
    # The size check measures the primary alone, never the left-out server.
    assert [p.name for p in measured] == ["Primary Server"]


@pytest.mark.asyncio
async def test_setup_leaves_out_an_automatic_fallback_of_a_non_ollama_type(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One HGA added on its own is logged at INFO, with no repair issue."""
    caplog.set_level("INFO")
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    second_openai = ModelProviderConfig(
        entry_id="openai2",
        name="OpenAI Work",
        provider_type="openai",
        capabilities={"embedding"},
        data={"settings": {}},
        deployment="cloud",
    )
    data.providers[second_openai.entry_id] = second_openai
    data.fallback_chains["embedding"] = [data.providers["openai1"], second_openai]
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "chosen_fallback_ids", lambda *_args: set())

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    # No fallback in the chain: the primary alone is wrapped too, so its
    # errors are reported without a request header (h11 echoes a rejected key).
    assert len(data.captured_embedding_chain.get("chain", [])) <= 1
    assert not _other_model_issue(hass, entry.entry_id)
    assert any(
        r.levelname == "INFO" and "OpenAI Work left out" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.asyncio
async def test_the_left_out_issue_clears_once_nothing_is_left_out(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saving the form drops the fallback; the next setup clears the issue."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.fallback_chains["embedding"] = [data.providers["openai1"]]
    ir.async_create_issue(
        hass,
        DOMAIN,
        f"embedding_fallback_other_model_{entry.entry_id}",
        is_fixable=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key="embedding_fallback_other_model",
    )
    _patch_setup_dependencies(hass, monkeypatch, data)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert not _other_model_issue(hass, entry.entry_id)


def _capture_index_model(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Record the client the memory store's index embeds with."""
    seen: dict[str, Any] = {}

    def _index_config(**kwargs: Any) -> dict[str, Any]:
        seen["model"] = kwargs["embed"].args[0]
        return kwargs

    monkeypatch.setattr(hga_component, "PostgresIndexConfig", _index_config)
    return seen


def _second_ollama(url: str, entry_id: str = "ollama2") -> ModelProviderConfig:
    return ModelProviderConfig(
        entry_id=entry_id,
        name="Ollama Secondary",
        provider_type="ollama",
        capabilities={"embedding"},
        # Its own model setting is never used: every Ollama server embeds
        # with the one configured model.
        data={"settings": {"base_url": url, "embedding_model": "nomic-fallback"}},
        deployment="edge",
    )


@pytest.mark.asyncio
async def test_another_ollama_server_embeds_with_the_configured_model(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kept fallback runs at its own URL with the primary's model (#749)."""
    fallback_url = "http://ollama-fallback:11434"
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_EMBEDDING_MODEL_PROVIDER] = "ollama"
    data.options[CONF_OLLAMA_EMBEDDING_MODEL] = "configured-embed"
    data.providers["ollama1"].data["settings"]["base_url"] = "http://ollama"
    second = _second_ollama(fallback_url)
    data.providers[second.entry_id] = second
    data.fallback_chains["embedding"] = [data.providers["ollama1"], second]
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    monkeypatch.setattr(
        hga_component,
        "OllamaEmbeddings",
        lambda *_args, model, base_url, **_kwargs: FakeEmbeddings(
            f"{model}@{base_url}"
        ),
    )
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    chain = data.captured_embedding_chain["chain"]
    assert [model.name for model, _deployment, _provider_id in chain] == [
        "configured-embed@http://ollama",
        f"configured-embed@{fallback_url}",
    ]


def _ollama_primary_with_a_second_server(
    second_settings: dict[str, Any] | None = None,
) -> FallbackSetupData:
    """Return setup data: chat and summarization on Ollama, a second one behind."""
    data = _fallback_setup_data()
    data.options.update(
        {
            CONF_CHAT_MODEL_PROVIDER: "ollama",
            CONF_SUMMARIZATION_MODEL_PROVIDER: "ollama",
            CONF_OLLAMA_CHAT_MODEL: "qwen3.5:4b-q4_K_M",
            CONF_OLLAMA_CHAT_CONTEXT_SIZE: 8192,
            CONF_OLLAMA_CHAT_KEEPALIVE: "10m",
            CONF_OLLAMA_SUMMARIZATION_MODEL: "qwen3.5:4b-q4_K_M",
            CONF_OLLAMA_SUMMARIZATION_CONTEXT_SIZE: 4096,
        }
    )
    # A provider added in the UI stores only how to reach it.
    second = ModelProviderConfig(
        entry_id="ollama2",
        name="Mac mini",
        provider_type="ollama",
        capabilities={"chat", "summarization"},
        data={
            "settings": {
                "base_url": "http://mac-mini:11434",
                **(second_settings or {}),
            }
        },
        deployment="edge",
    )
    data.providers[second.entry_id] = second
    primary = data.providers["ollama1"]
    data.fallback_chains["chat"] = [primary, second]
    data.fallback_chains["summarization"] = [primary, second]
    return data


async def _fallback_configurable(
    hass: Any, monkeypatch: pytest.MonkeyPatch, data: FallbackSetupData, attr: str
) -> dict[str, Any]:
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    _patch_setup_dependencies(hass, monkeypatch, data)
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    model = getattr(entry.runtime_data, attr)
    assert isinstance(model, FallbackChatModel)
    assert [provider_id for _m, _d, provider_id in model.chain] == [
        "ollama1",
        "ollama2",
    ]
    return cast("FakeConfiguredModel", model.chain[1][0]).config["configurable"]


@pytest.mark.asyncio
async def test_a_second_ollama_server_runs_the_primarys_model_and_context(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A fallback of the primary's type runs what the feature is set to (#1022).

    It used to ask the second server for the recommended model (gpt-oss) at
    32K: a model it may not have, at a context an 8 GB machine cannot hold.
    """
    data = _ollama_primary_with_a_second_server()

    chat = await _fallback_configurable(hass, monkeypatch, data, "chat_model")

    assert chat["model"] == "qwen3.5:4b-q4_K_M"
    assert chat["num_ctx"] == 8192
    assert chat["keep_alive"] == "10m"


@pytest.mark.asyncio
async def test_a_second_ollama_server_summarizes_with_the_primarys_settings(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _ollama_primary_with_a_second_server()

    summary = await _fallback_configurable(
        hass, monkeypatch, data, "summarization_model"
    )

    assert summary["model"] == "qwen3.5:4b-q4_K_M"
    assert summary["num_ctx"] == 4096


@pytest.mark.asyncio
async def test_a_fallbacks_own_model_setting_still_comes_first(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A provider that stores its own model and context (a legacy one) keeps them."""
    data = _ollama_primary_with_a_second_server(
        {"chat_model": "llama-own", "chat_context": 2048}
    )

    chat = await _fallback_configurable(hass, monkeypatch, data, "chat_model")

    assert chat["model"] == "llama-own"
    assert chat["num_ctx"] == 2048
    assert chat["keep_alive"] == "10m"


@pytest.mark.asyncio
async def test_with_the_primary_down_at_setup_the_backup_runs_its_model(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The reporter's case: the laptop is away when Home Assistant starts (#1022).

    The primary is then a placeholder, which used to drop the config it was
    given, so the backup that answers was asked for gpt-oss at 32K again.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _ollama_primary_with_a_second_server()
    _patch_setup_dependencies(hass, monkeypatch, data)
    _capture_recheck(monkeypatch)

    async def _laptop_away(_hass: Any, url: str, **_kwargs: Any) -> bool:
        return "mac-mini" in url

    monkeypatch.setattr(hga_component, "ollama_healthy", _laptop_away)
    monkeypatch.setattr(
        hga_component,
        "configured_ollama_urls",
        lambda *_args, **_kwargs: ["http://ollama", "http://mac-mini:11434"],
    )

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    backup = cast("FakeConfiguredModel", _only_member(entry.runtime_data.chat_model))
    assert backup.config["configurable"]["model"] == "qwen3.5:4b-q4_K_M"
    assert backup.config["configurable"]["num_ctx"] == 8192


@pytest.mark.asyncio
async def test_a_second_ollama_server_sees_with_the_primarys_vision_model(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VLM reads its own primary, not the chat one."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _ollama_primary_with_a_second_server()
    data.options.update(
        {
            CONF_VLM_PROVIDER: "ollama",
            CONF_OLLAMA_VLM: "qwen2.5vl:7b",
            CONF_OLLAMA_VLM_CONTEXT_SIZE: 6144,
        }
    )
    second = data.providers["ollama2"]
    second.capabilities.add("vlm")
    data.fallback_chains["vlm"] = [data.providers["ollama1"], second]
    _patch_setup_dependencies(hass, monkeypatch, data)
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    vision_model = entry.runtime_data.vision_model
    assert isinstance(vision_model, FallbackVLM)
    vlm = cast("FakeConfiguredModel", vision_model.chain[1][0]).config["configurable"]
    assert vlm["model"] == "qwen2.5vl:7b"
    assert vlm["num_ctx"] == 6144


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary_model", "expected"),
    [
        ("gpt-primary-chat", "gpt-primary-chat"),
        # A fine-tune is the primary account's own (#1022 review).
        ("ft:gpt-4o:acme::abc123", RECOMMENDED_OPENAI_CHAT_MODEL),
    ],
    ids=["public_model", "fine_tune"],
)
async def test_a_second_openai_account_runs_the_primarys_model(
    hass: Any, monkeypatch: pytest.MonkeyPatch, primary_model: str, expected: str
) -> None:
    """OpenAI names its model `model_name`; the second account runs it too."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    second = ModelProviderConfig(
        entry_id="openai2",
        name="OpenAI second account",
        provider_type="openai",
        capabilities={"chat"},
        data={"settings": {"api_key": "sk-second"}},
        deployment="cloud",
    )
    data.providers[second.entry_id] = second
    data.fallback_chains["chat"] = [data.providers["openai1"], second]
    data.options[CONF_OPENAI_CHAT_MODEL] = primary_model
    _patch_setup_dependencies(hass, monkeypatch, data)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    chat_model = entry.runtime_data.chat_model
    assert isinstance(chat_model, FallbackChatModel)
    fallback = cast("FakeConfiguredModel", chat_model.chain[1][0])
    assert fallback.config["configurable"]["model_name"] == expected


@pytest.mark.asyncio
async def test_another_compatible_server_keeps_its_own_model(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each OpenAI-compatible server serves its own models (#1022 review)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    server_a = _compatible("a", "http://a/v1", "key-a", {"chat"})
    server_b = _compatible("b", "http://b/v1", "key-b", {"chat"})
    data.providers = {server_a.entry_id: server_a, server_b.entry_id: server_b}
    data.fallback_chains = {"chat": [server_a, server_b]}
    data.options.update(
        {
            CONF_CHAT_MODEL_PROVIDER: "openai_compatible",
            CONF_OPENAI_COMPATIBLE_BASE_URL: "http://a/v1",
            CONF_OPENAI_COMPATIBLE_API_KEY: "key-a",
            CONF_OPENAI_COMPATIBLE_CHAT_MODEL: "local-only-model",
        }
    )
    _patch_setup_dependencies(hass, monkeypatch, data)

    async def _healthy(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(hga_component, "openai_compatible_healthy", _healthy)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    chat_model = entry.runtime_data.chat_model
    assert isinstance(chat_model, FallbackChatModel)
    fallback = cast("FakeConfiguredModel", chat_model.chain[1][0])
    assert fallback.config["configurable"]["model_name"] != "local-only-model"


@pytest.mark.asyncio
async def test_a_fallback_of_another_type_keeps_its_recommended_model(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An Ollama fallback behind an OpenAI primary cannot run the OpenAI model."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.providers["ollama1"].data["settings"].pop("chat_model")
    _patch_setup_dependencies(hass, monkeypatch, data)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    chat_model = entry.runtime_data.chat_model
    assert isinstance(chat_model, FallbackChatModel)
    fallback = cast("FakeConfiguredModel", chat_model.chain[1][0])
    assert fallback.config["configurable"]["model"] == RECOMMENDED_OLLAMA_CHAT_MODEL
    assert fallback.config["configurable"]["num_ctx"] == RECOMMENDED_OLLAMA_CONTEXT_SIZE


@pytest.mark.asyncio
async def test_a_primary_down_at_boot_keeps_the_store_indexed(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Its client is still built, so writes fail while it is down.

    Without it the store opened with no index, and memories saved during the
    outage were stored without a vector no search finds again (#751 review).
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.openai_available = False
    data.fallback_chains["embedding"] = [data.providers["openai1"]]
    _patch_setup_dependencies(hass, monkeypatch, data)
    seen = _capture_index_model(monkeypatch)
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert isinstance(seen["model"], UnavailableEmbeddings)
    assert "Embedding provider OpenAI is not available" in caplog.text
    assert "No embeddings provider available" not in caplog.text
    with pytest.raises(EmbeddingsUnavailableError):
        await seen["model"].aembed_documents(["a memory"])


@pytest.mark.asyncio
async def test_a_fallback_that_fails_to_build_still_keeps_the_index(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A healthy fallback whose client cannot be built is no embedding either."""
    fallback_url = "http://ollama-fallback:11434"

    async def _only_fallback_up(_hass: Any, url: str, **_kwargs: Any) -> bool:
        return url == fallback_url

    def _broken(*_args: Any, **_kwargs: Any) -> Any:
        msg = "bad client config"
        raise ValueError(msg)

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_EMBEDDING_MODEL_PROVIDER] = "ollama"
    data.providers["ollama1"].data["settings"]["base_url"] = "http://ollama"
    second = _second_ollama(fallback_url)
    data.providers[second.entry_id] = second
    data.fallback_chains["embedding"] = [data.providers["ollama1"], second]
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    monkeypatch.setattr(hga_component, "ollama_healthy", _only_fallback_up)
    monkeypatch.setattr(hga_component, "OllamaEmbeddings", _broken)
    seen = _capture_index_model(monkeypatch)
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert isinstance(seen["model"], UnavailableEmbeddings)


@pytest.mark.asyncio
async def test_a_fallback_that_is_the_primarys_client_is_no_fallback(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second OpenAI provider, or Ollama at the primary's URL, is dropped."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    second_openai = ModelProviderConfig(
        entry_id="openai2",
        name="OpenAI 2",
        provider_type="openai",
        capabilities={"embedding"},
        data={"settings": {"api_key": "sk-other"}},
        deployment="cloud",
    )
    data.providers[second_openai.entry_id] = second_openai
    data.fallback_chains["embedding"] = [data.providers["openai1"], second_openai]
    _patch_setup_dependencies(hass, monkeypatch, data)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    # One client: no FallbackEmbeddings wrapper, so no false "fell back".
    # No fallback in the chain: the primary alone is wrapped too, so its
    # errors are reported without a request header (h11 echoes a rejected key).
    assert len(data.captured_embedding_chain.get("chain", [])) <= 1


@pytest.mark.asyncio
async def test_setup_embedding_chain_skips_unavailable_primary(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    An unavailable primary is not replaced by a fallback of another model.

    Embedding with the Ollama fallbacks would mix their vectors with the
    OpenAI ones already stored (#751), so embeddings stay off until the
    primary is back.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.openai_embeddings_available = False
    ollama_provider = data.providers["ollama1"]
    secondary_ollama = ModelProviderConfig(
        entry_id="ollama2",
        name="Ollama Secondary",
        provider_type="ollama",
        capabilities={"embedding"},
        data=ollama_provider.data,
        deployment="edge",
    )
    data.providers[secondary_ollama.entry_id] = secondary_ollama
    data.fallback_chains["embedding"] = [
        data.providers["openai1"],
        ollama_provider,
        secondary_ollama,
    ]
    _patch_setup_dependencies(hass, monkeypatch, data)

    result = await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert result is True
    # No fallback in the chain: the primary alone is wrapped too, so its
    # errors are reported without a request header (h11 echoes a rejected key).
    assert len(data.captured_embedding_chain.get("chain", [])) <= 1
    # The store keeps its index with a stand-in that fails at once.
    assert "Embedding provider OpenAI is not available" in caplog.text


@pytest.mark.asyncio
async def test_setup_model_fallback_skips_unavailable_primary(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Unavailable primary chat-like models must not short-circuit fallback."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.openai_available = False
    _patch_setup_dependencies(hass, monkeypatch, data)

    result = await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert result is True
    chat_model = cast(
        "FakeConfiguredModel", _only_member(entry.runtime_data.chat_model)
    )
    assert chat_model.base.name == "ollama"
    assert chat_model.config["configurable"]["model"] == "qwen-chat-fallback"

    vision_model = cast(
        "FakeConfiguredModel", _only_member(entry.runtime_data.vision_model)
    )
    assert vision_model.base.name == "ollama"
    assert vision_model.config["configurable"]["model"] == "llava-fallback"

    summarization_model = cast(
        "FakeConfiguredModel", _only_member(entry.runtime_data.summarization_model)
    )
    assert summarization_model.base.name == "ollama"
    assert (
        summarization_model.config["configurable"]["model"] == "qwen-summary-fallback"
    )
    assert entry.runtime_data.model_deployments["chat"] == "edge"
    assert entry.runtime_data.model_deployments["vlm"] == "edge"
    assert entry.runtime_data.model_deployments["summarization"] == "edge"
    assert "Fallback selected at setup for chat" in caplog.text
    assert "using provider ollama1 (deployment=edge)" in caplog.text


@pytest.mark.asyncio
async def test_setup_model_fallback_sends_persistent_notification(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setup-selected fallbacks notify even when no mobile notify service exists."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    calls: list[dict[str, Any]] = []
    _register_capture_service(hass, "persistent_notification", "create", calls)
    data = _fallback_setup_data()
    data.openai_available = False
    _patch_setup_dependencies(hass, monkeypatch, data)

    result = await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert result is True
    assert calls
    chat_call = next(call for call in calls if "for chat" in call["data"]["message"])
    payload = chat_call["data"]
    assert chat_call["domain"] == "persistent_notification"
    assert chat_call["service"] == "create"
    assert payload["title"] == "HGA model fallback active"
    assert payload["message"] == (
        "Using Ollama for chat; OpenAI was unavailable at startup."
    )


@pytest.mark.asyncio
async def test_runtime_cloud_model_fallback_sends_mobile_notification_once(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runtime cloud fallbacks notify once and include the cost warning."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    calls: list[dict[str, Any]] = []
    _register_capture_service(hass, "notify", "mobile_app_phone", calls)
    data = _fallback_setup_data()
    data.options[CONF_CHAT_MODEL_PROVIDER] = "ollama"
    data.options[CONF_NOTIFY_SERVICE] = "notify.mobile_app_phone"
    data.fallback_chains["chat"] = [
        data.providers["ollama1"],
        data.providers["openai1"],
    ]
    data.deployments["chat"] = "edge"
    _patch_setup_dependencies(hass, monkeypatch, data)

    result = await cast("Any", hga_component).async_setup_entry(hass, entry)
    assert result is True
    calls.clear()

    chat_model = entry.runtime_data.chat_model
    assert isinstance(chat_model, FallbackChatModel)
    primary = cast("Any", chat_model.chain[0][0])
    fallback = cast("Any", chat_model.chain[1][0])
    primary.ainvoke = AsyncMock(side_effect=HomeAssistantError("edge down"))
    fallback.ainvoke = AsyncMock(return_value=type("Msg", (), {"content": "ok"})())

    assert (await chat_model.ainvoke(["hello"])).content == "ok"
    assert (await chat_model.ainvoke(["hello"])).content == "ok"
    await hass.async_block_till_done()

    assert len(calls) == 1
    payload = calls[0]["data"]
    assert calls[0]["domain"] == "notify"
    assert calls[0]["service"] == "mobile_app_phone"
    assert payload["title"] == "HGA model fallback active"
    assert "Using OpenAI for chat; Ollama failed." in payload["message"]
    assert "Cloud model usage may incur provider costs." in payload["message"]
    assert payload["data"]["tag"].startswith("hga_model_fallback_chat_")


@pytest.mark.asyncio
async def test_model_fallback_notification_strips_role_prefixes(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provider role prefixes should not be repeated in fallback notifications."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    calls: list[dict[str, Any]] = []
    _register_capture_service(hass, "notify", "mobile_app_phone", calls)
    data = _fallback_setup_data()
    data.providers["ollama1"] = ModelProviderConfig(
        entry_id="ollama1",
        name="Primary Ollama",
        provider_type="ollama",
        capabilities={"chat", "embedding"},
        data=data.providers["ollama1"].data,
        deployment="edge",
    )
    data.providers["openai1"] = ModelProviderConfig(
        entry_id="openai1",
        name="Primary OpenAI",
        provider_type="openai",
        capabilities={"chat", "embedding"},
        data=data.providers["openai1"].data,
        deployment="cloud",
    )
    data.options[CONF_CHAT_MODEL_PROVIDER] = "ollama"
    data.options[CONF_NOTIFY_SERVICE] = "notify.mobile_app_phone"
    data.fallback_chains["chat"] = [
        data.providers["ollama1"],
        data.providers["openai1"],
    ]
    data.deployments["chat"] = "edge"
    _patch_setup_dependencies(hass, monkeypatch, data)

    result = await cast("Any", hga_component).async_setup_entry(hass, entry)
    assert result is True
    calls.clear()

    chat_model = entry.runtime_data.chat_model
    assert isinstance(chat_model, FallbackChatModel)
    primary = cast("Any", chat_model.chain[0][0])
    fallback = cast("Any", chat_model.chain[1][0])
    primary.ainvoke = AsyncMock(side_effect=HomeAssistantError("edge down"))
    fallback.ainvoke = AsyncMock(return_value=type("Msg", (), {"content": "ok"})())

    assert (await chat_model.ainvoke(["hello"])).content == "ok"
    await hass.async_block_till_done()

    message = calls[0]["data"]["message"]
    assert "Primary OpenAI" not in message
    assert "Primary provider Primary Ollama" not in message
    assert message.startswith("Using OpenAI for chat; Ollama failed.")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("saved_chat_model", "sent_chat_model"),
    [
        (None, RECOMMENDED_GEMINI_CHAT_MODEL),
        ("gemini-2.5-flash", "gemini-3.5-flash-lite"),
    ],
)
async def test_setup_gemini3_chat_binds_recommended_temperature(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    saved_chat_model: str | None,
    sent_chat_model: str,
) -> None:
    """
    A Gemini 3 chat primary on the default temperature binds 1.0, top_p unset.

    Guards the Gemini 3 detuning fix: the configurable-fields path always sets
    temperature explicitly, so without the setup-time rebind every default
    install would send 0.2 - which Google advises against for Gemini 3. The
    fallback leg exercises _configured_cloud_model for a second Gemini entry.

    A deprecated ID Google answers with a Gemini 3 model (#1109) is sent as
    that model, primary and fallback alike, so the client library applies
    Gemini 3 handling too.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()

    gemini_primary = ModelProviderConfig(
        entry_id="gemini1",
        name="Gemini",
        provider_type="gemini",
        capabilities={"chat"},
        data={"settings": {"api_key": "gm-test"}},
        deployment="cloud",
    )
    gemini_fallback = ModelProviderConfig(
        entry_id="gemini2",
        name="Gemini Fallback",
        provider_type="gemini",
        capabilities={"chat"},
        data={"settings": {"api_key": "gm-test-2", "chat_model": "gemini-3.5-flash"}},
        deployment="cloud",
    )
    data.providers[gemini_primary.entry_id] = gemini_primary
    data.providers[gemini_fallback.entry_id] = gemini_fallback
    data.options[CONF_CHAT_MODEL_PROVIDER] = "gemini"
    data.options[CONF_GEMINI_API_KEY] = "gm-test"
    # CONF_GEMINI_CHAT_MODEL left unset -> RECOMMENDED_GEMINI_CHAT_MODEL,
    # the Gemini 3 default every fresh install gets.
    if saved_chat_model is not None:
        data.options[CONF_GEMINI_CHAT_MODEL] = saved_chat_model
    data.fallback_chains["chat"] = [gemini_primary, gemini_fallback]
    _patch_setup_dependencies(hass, monkeypatch, data)

    async def _healthy(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(hga_component, "gemini_healthy", _healthy)
    monkeypatch.setattr(
        hga_component,
        "ChatGoogleGenerativeAI",
        lambda *_args, **_kwargs: FakeRunnable("gemini"),
    )
    monkeypatch.setattr(
        hga_component,
        "GoogleGenerativeAIEmbeddings",
        lambda *_args, **_kwargs: FakeEmbeddings("gemini"),
    )

    result = await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert result is True
    chat_model = entry.runtime_data.chat_model
    assert isinstance(chat_model, FallbackChatModel)

    primary = cast("FakeConfiguredModel", chat_model.chain[0][0])
    primary_config = primary.config["configurable"]
    assert primary_config["model"] == sent_chat_model
    assert primary_config["temperature"] == GEMINI_3_RECOMMENDED_TEMPERATURE
    assert primary_config["top_p"] is None

    fallback = cast("FakeConfiguredModel", chat_model.chain[1][0])
    fallback_config = fallback.config["configurable"]
    # Saved as the deprecated gemini-3.5-flash, which Google answers with
    # gemini-3.6-flash.
    assert fallback_config["model"] == "gemini-3.6-flash"
    assert fallback_config["temperature"] == GEMINI_3_RECOMMENDED_TEMPERATURE
    assert fallback_config["top_p"] is None


def _anthropic_primary_setup_data() -> FallbackSetupData:
    """Chat on Anthropic with an Ollama fallback; everything else on OpenAI."""
    data = _fallback_setup_data()
    anthropic_provider = ModelProviderConfig(
        entry_id="anthropic1",
        name="Anthropic",
        provider_type="anthropic",
        capabilities={"chat"},
        data={"settings": {"api_key": "sk-ant-test"}},
        deployment="cloud",
    )
    data.providers[anthropic_provider.entry_id] = anthropic_provider
    data.options[CONF_CHAT_MODEL_PROVIDER] = "anthropic"
    data.options[CONF_ANTHROPIC_API_KEY] = "sk-ant-test"
    data.fallback_chains["chat"] = [anthropic_provider, data.providers["ollama1"]]
    return data


def _patch_anthropic_provider(
    monkeypatch: pytest.MonkeyPatch, prime: Any
) -> FakeRunnable:
    """Make Anthropic healthy, stub its model class, and install ``prime``."""

    async def _healthy(*_args: Any, **_kwargs: Any) -> bool:
        return True

    fake = FakeRunnable("anthropic")
    monkeypatch.setattr(hga_component, "anthropic_healthy", _healthy)
    monkeypatch.setattr(
        hga_component, "SharedClientChatAnthropic", lambda *_a, **_kw: fake
    )
    monkeypatch.setattr(hga_component, "async_prime_async_client", prime)
    return fake


@pytest.mark.asyncio
async def test_claude_haiku_5_5_off_chat_feature_calls_do_not_think(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Vision and summary calls on Haiku 5.5 send thinking off (#1109).

    Claude 5 thinks when nothing is sent; these calls never asked for it on
    Claude 4. Covers a primary and a fallback member. Chat is left to the
    user's thinking setting.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _anthropic_primary_setup_data()
    anthropic_provider = data.providers["anthropic1"]
    anthropic_provider.capabilities.update({"vlm", "summarization"})
    anthropic_provider.data["settings"]["summarization_model"] = "claude-haiku-5-5"
    data.options[CONF_CHAT_MODEL_PROVIDER] = "openai"
    data.options[CONF_VLM_PROVIDER] = "anthropic"
    data.options[CONF_ANTHROPIC_VLM] = "claude-haiku-5-5"
    data.fallback_chains["chat"] = [data.providers["openai1"], anthropic_provider]
    data.fallback_chains["vlm"] = [anthropic_provider, data.providers["ollama1"]]
    data.fallback_chains["summarization"] = [
        data.providers["openai1"],
        anthropic_provider,
    ]
    _patch_setup_dependencies(hass, monkeypatch, data)
    _patch_anthropic_provider(monkeypatch, AsyncMock())

    assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True

    runtime = entry.runtime_data
    vlm_primary = _configurable(runtime.vision_model, 0)
    assert vlm_primary["model"] == "claude-haiku-5-5"
    assert vlm_primary["thinking"] == {"type": "disabled"}
    summary_fallback = _configurable(runtime.summarization_model, 1)
    assert summary_fallback["model"] == "claude-haiku-5-5"
    assert summary_fallback["thinking"] == {"type": "disabled"}
    assert "thinking" not in _configurable(runtime.chat_model, 1)


@pytest.mark.asyncio
async def test_claude_sonnet_5_6_off_chat_feature_calls_think_least(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sonnet 5.6 refuses thinking off; vision asks for the lowest effort."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _anthropic_primary_setup_data()
    anthropic_provider = data.providers["anthropic1"]
    anthropic_provider.capabilities.add("vlm")
    data.options[CONF_CHAT_MODEL_PROVIDER] = "openai"
    data.options[CONF_VLM_PROVIDER] = "anthropic"
    data.options[CONF_ANTHROPIC_VLM] = "claude-sonnet-5-6"
    data.fallback_chains["chat"] = [data.providers["openai1"]]
    data.fallback_chains["vlm"] = [anthropic_provider, data.providers["ollama1"]]
    _patch_setup_dependencies(hass, monkeypatch, data)
    _patch_anthropic_provider(monkeypatch, AsyncMock())

    assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True

    vlm_primary = _configurable(entry.runtime_data.vision_model, 0)
    assert vlm_primary["model"] == "claude-sonnet-5-6"
    assert vlm_primary["reasoning_effort"] == "low"
    assert "thinking" not in vlm_primary


@pytest.mark.asyncio
async def test_setup_primes_the_anthropic_client_before_publishing_it(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SDK client is primed once, off the loop, on the instance the chain uses."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _anthropic_primary_setup_data()
    _patch_setup_dependencies(hass, monkeypatch, data)
    prime = AsyncMock()
    fake = _patch_anthropic_provider(monkeypatch, prime)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True

    prime.assert_awaited_once_with(hass, fake)
    chat_model = entry.runtime_data.chat_model
    assert isinstance(chat_model, FallbackChatModel)
    primary = cast("FakeConfiguredModel", chat_model.chain[0][0])
    assert primary.base is fake
    assert chat_model.chain[0][2] == "anthropic1"


@pytest.mark.asyncio
async def test_setup_drops_the_anthropic_provider_when_priming_fails(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A client that cannot be built off the loop is never built on it (#618)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _anthropic_primary_setup_data()
    _patch_setup_dependencies(hass, monkeypatch, data)
    prime = AsyncMock(side_effect=RuntimeError("executor down"))
    fake = _patch_anthropic_provider(monkeypatch, prime)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True

    prime.assert_awaited_once()
    assert fake.configured == []
    chat_model = _only_member(entry.runtime_data.chat_model)
    assert isinstance(chat_model, FakeConfiguredModel)
    assert chat_model.base.name == "ollama"
    assert "Anthropic provider init failed; continuing without it." in caplog.text


def _capture_recheck(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Collect the probes setup schedules instead of starting a recheck."""
    scheduled: list[Any] = []
    monkeypatch.setattr(
        hga_component,
        "async_schedule_provider_recheck",
        lambda _hass, _entry, probes: scheduled.extend(probes),
    )
    return scheduled


@pytest.mark.asyncio
async def test_setup_schedules_a_recheck_for_providers_that_failed(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A chained provider that failed its setup check is re-probed (issue #711).

    OpenAI has a key, sits in every chain and failed, so it is re-checked.
    Gemini has a key and failed too, but no category uses it: a spare key
    coming back must not reload the entry. Ollama passed and is left alone.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.openai_available = False
    data.options[CONF_GEMINI_API_KEY] = "gm-spare"
    _patch_setup_dependencies(hass, monkeypatch, data)
    scheduled = _capture_recheck(monkeypatch)

    result = await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert result is True
    assert [probe.label for probe in scheduled] == ["OpenAI"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("uses_ollama", "expected"), [(True, ["Ollama (http://ollama)"]), (False, [])]
)
async def test_setup_rechecks_a_failed_ollama_url_only_when_a_chain_uses_it(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    uses_ollama: bool,  # noqa: FBT001
    expected: list[str],
) -> None:
    """
    Ollama URLs are health-checked even on installs that never use Ollama.

    The default URL failing there is expected, so it must not be polled.
    """
    checked: list[str] = []

    async def _ollama_down(_hass: Any, url: str, **_kwargs: Any) -> bool:
        checked.append(url)
        return False

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    if not uses_ollama:
        del data.providers["ollama1"]
        for category, chain in data.fallback_chains.items():
            data.fallback_chains[category] = chain[:1]
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "ollama_healthy", _ollama_down)
    scheduled = _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert checked == ["http://ollama"], "the Ollama URL was not health-checked"
    assert [probe.label for probe in scheduled] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("embedding_url", "categories", "expected"),
    [
        (None, ("chat",), ["OpenAI-compatible (http://oc/v1)"]),
        # Behind an OpenAI primary an OpenAI-compatible embedding fallback
        # embeds with another model, so it is left out (#751) and its URL is
        # never used.
        ("http://emb/v1", ("chat", "embedding"), ["OpenAI-compatible (http://oc/v1)"]),
        ("http://emb/v1", ("embedding",), []),
        # Chat only: a separate embedding URL is never used.
        ("http://emb/v1", ("chat",), ["OpenAI-compatible (http://oc/v1)"]),
    ],
)
async def test_setup_rechecks_each_failed_openai_compatible_url_once(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    embedding_url: str | None,
    categories: tuple[str, ...],
    expected: list[str],
) -> None:
    """Each URL is probed once, only for the chains that use it, without creds."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    compatible = ModelProviderConfig(
        entry_id="oc1",
        name="Local server",
        provider_type="openai_compatible",
        capabilities={"chat"},
        # The options below are written from these settings in production.
        data={"settings": {"base_url": "http://user:pw@oc/v1", "api_key": "oc-key"}},
        deployment="edge",
    )
    data.providers[compatible.entry_id] = compatible
    for category in categories:
        data.fallback_chains[category] = [*data.fallback_chains[category], compatible]
    data.options[CONF_OPENAI_COMPATIBLE_BASE_URL] = "http://user:pw@oc/v1"
    data.options[CONF_OPENAI_COMPATIBLE_API_KEY] = "oc-key"
    if embedding_url:
        data.options[CONF_OPENAI_COMPATIBLE_EMBEDDING_URL] = embedding_url
    _patch_setup_dependencies(hass, monkeypatch, data)
    scheduled = _capture_recheck(monkeypatch)
    validated: list[tuple[str, Any, Any]] = []

    async def _validate(
        _hass: Any, url: str, key: Any, _timeout: float, **kwargs: Any
    ) -> None:
        validated.append((url, key, kwargs.get("capability_path")))

    monkeypatch.setattr(hga_component, "validate_openai_compatible_url", _validate)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert [probe.label for probe in scheduled] == expected
    for probe in scheduled:
        await probe.probe()
    # The probe still reaches the real URL; only the log label is redacted.
    probed = {"http://oc/v1": "http://user:pw@oc/v1", "http://emb/v1": "http://emb/v1"}
    assert validated == [
        (
            probed[label.removeprefix("OpenAI-compatible (").rstrip(")")],
            "oc-key",
            "/chat/completions",
        )
        for label in expected
    ]


@pytest.mark.asyncio
async def test_setup_checks_embeddings_with_their_own_key_on_a_shared_url(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A shared URL with a different embedding key gets its own check and probe.

    Copying the chat key's failure to embeddings while the recheck probed with
    the embedding key reloaded the entry forever without restoring anything.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    compatible = ModelProviderConfig(
        entry_id="oc1",
        name="Local server",
        provider_type="openai_compatible",
        capabilities={"embedding"},
        data={"settings": {"base_url": "http://oc/v1"}},
        deployment="edge",
    )
    data.providers[compatible.entry_id] = compatible
    data.fallback_chains["embedding"] = [
        *data.fallback_chains["embedding"],
        compatible,
    ]
    data.options[CONF_OPENAI_COMPATIBLE_BASE_URL] = "http://oc/v1"
    data.options[CONF_OPENAI_COMPATIBLE_API_KEY] = "expired-chat-key"
    data.options[CONF_OPENAI_COMPATIBLE_EMBEDDING_URL] = "http://oc/v1"
    data.options[CONF_OPENAI_COMPATIBLE_EMBEDDING_API_KEY] = "good-embedding-key"
    _patch_setup_dependencies(hass, monkeypatch, data)
    checked_keys: list[Any] = []

    async def _healthy_with_good_key(
        _hass: Any, _url: Any, key: Any = None, **_kwargs: Any
    ) -> bool:
        checked_keys.append(key)
        return key == "good-embedding-key"

    monkeypatch.setattr(
        hga_component, "openai_compatible_healthy", _healthy_with_good_key
    )
    scheduled = _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert checked_keys == ["expired-chat-key", "good-embedding-key"]
    # Embeddings passed with their own key; the unused chat key is not polled.
    assert scheduled == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configured_url",
    [
        "http://ollama-fallback:11434",
        # Saved without a scheme or with a trailing slash: still one server,
        # checked and looked up under the same key.
        "ollama-fallback:11434",
        "http://ollama-fallback:11434/",
    ],
)
async def test_setup_builds_a_fallback_only_ollama_provider_at_its_own_url(
    hass: Any, monkeypatch: pytest.MonkeyPatch, configured_url: str
) -> None:
    """
    An Ollama provider used only as a fallback is checked and built (issue #749).

    Only each category's head provider reaches the options, so with OpenAI as
    every primary no Ollama URL is configured and setup used to check only
    the default one. The fallback's own server was never built and every
    chain came out with OpenAI alone.
    """
    fallback_url = "http://ollama-fallback:11434"
    checked: list[str] = []

    async def _only_fallback_up(_hass: Any, url: str, **_kwargs: Any) -> bool:
        checked.append(url)
        return url == fallback_url

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    del data.options[CONF_OLLAMA_URL]
    data.options[CONF_OLLAMA_EMBEDDING_MODEL] = "configured-embed"
    data.providers["ollama1"].data["settings"]["base_url"] = configured_url
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    monkeypatch.setattr(hga_component, "ollama_healthy", _only_fallback_up)
    monkeypatch.setattr(
        hga_component,
        "ChatOllama",
        lambda *_args, base_url, **_kwargs: FakeRunnable(f"ollama@{base_url}"),
    )
    monkeypatch.setattr(
        hga_component,
        "OllamaEmbeddings",
        lambda *_args, model, base_url, **_kwargs: FakeEmbeddings(
            f"{model}@{base_url}"
        ),
    )
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert checked.count(fallback_url) == 1
    for model in (
        entry.runtime_data.chat_model,
        entry.runtime_data.vision_model,
        entry.runtime_data.summarization_model,
    ):
        assert isinstance(model, (FallbackChatModel, FallbackVLM))
        fallback = cast("FakeConfiguredModel", model.chain[1][0])
        assert fallback.base.name == f"ollama@{fallback_url}"
    # Behind the OpenAI primary it would embed with another model (#751).
    # No fallback in the chain: the primary alone is wrapped too, so its
    # errors are reported without a request header (h11 echoes a rejected key).
    assert len(data.captured_embedding_chain.get("chain", [])) <= 1


@pytest.mark.asyncio
async def test_setup_rechecks_a_fallback_only_ollama_url_that_failed(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A down fallback-only Ollama server is re-checked; the unused default is not."""
    fallback_url = "http://ollama-fallback:11434"

    async def _ollama_down(*_args: Any, **_kwargs: Any) -> bool:
        return False

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    del data.options[CONF_OLLAMA_URL]
    data.providers["ollama1"].data["settings"]["base_url"] = fallback_url
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    monkeypatch.setattr(hga_component, "ollama_healthy", _ollama_down)
    scheduled = _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert [probe.label for probe in scheduled] == [f"Ollama ({fallback_url})"]
    # The down server is left out of every chain until the re-check reloads.
    for model in (
        entry.runtime_data.chat_model,
        entry.runtime_data.vision_model,
        entry.runtime_data.summarization_model,
    ):
        _only_member(model)
    # No fallback in the chain: the primary alone is wrapped too, so its
    # errors are reported without a request header (h11 echoes a rejected key).
    assert len(data.captured_embedding_chain.get("chain", [])) <= 1


@pytest.mark.asyncio
async def test_setup_continues_when_fallback_ollama_embeddings_fail_to_build(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A fallback Ollama embeddings client that fails to build is skipped, logged."""
    # Behind a basic-auth proxy: the password must never reach the log.
    fallback_url = _URL_WITH_PASSWORD

    def _broken_at_fallback(*_args: Any, base_url: str, **_kwargs: Any) -> Any:
        if base_url != fallback_url:
            return FakeEmbeddings(f"ollama@{base_url}")
        msg = "bad client config"
        raise ValueError(msg)

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_EMBEDDING_MODEL_PROVIDER] = "ollama"
    secondary_ollama = ModelProviderConfig(
        entry_id="ollama2",
        name="Ollama Secondary",
        provider_type="ollama",
        capabilities={"embedding"},
        data={"settings": {"base_url": fallback_url}},
        deployment="edge",
    )
    data.providers[secondary_ollama.entry_id] = secondary_ollama
    data.fallback_chains["embedding"] = [data.providers["ollama1"], secondary_ollama]
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    monkeypatch.setattr(hga_component, "OllamaEmbeddings", _broken_at_fallback)
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    # Embeddings stay on the primary alone; chat still gets its Ollama fallback.
    # No fallback in the chain: the primary alone is wrapped too, so its
    # errors are reported without a request header (h11 echoes a rejected key).
    assert len(data.captured_embedding_chain.get("chain", [])) <= 1
    assert isinstance(entry.runtime_data.chat_model, FallbackChatModel)
    assert (
        "Ollama embeddings init failed for http://ollama-fallback:11434 (ValueError)"
        in caplog.text
    )
    assert "s3cret" not in caplog.text


@pytest.mark.asyncio
async def test_setup_continues_when_a_fallback_ollama_chat_client_fails_to_build(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A fallback ChatOllama that fails to build is left out; its URL is redacted."""
    fallback_url = _URL_WITH_PASSWORD

    async def _only_fallback_up(_hass: Any, url: str, **_kwargs: Any) -> bool:
        return url == fallback_url

    def _broken_chat(*_args: Any, **_kwargs: Any) -> Any:
        msg = f"bad base_url {fallback_url}"
        raise ValueError(msg)

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    del data.options[CONF_OLLAMA_URL]
    data.providers["ollama1"].data["settings"]["base_url"] = fallback_url
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    monkeypatch.setattr(hga_component, "ollama_healthy", _only_fallback_up)
    monkeypatch.setattr(hga_component, "ChatOllama", _broken_chat)
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    _only_member(entry.runtime_data.chat_model)
    assert "Ollama provider init failed for http://ollama-fallback:11434" in caplog.text
    # The client's error text quotes the URL, so no traceback is logged.
    assert "s3cret" not in caplog.text


@pytest.mark.asyncio
async def test_setup_rechecks_one_server_spelled_two_ways_once(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Options and provider spelling one down server differently: one probe."""

    async def _ollama_down(*_args: Any, **_kwargs: Any) -> bool:
        return False

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_OLLAMA_URL] = "ollama-fallback:11434/"
    data.providers["ollama1"].data["settings"]["base_url"] = (
        "http://ollama-fallback:11434"
    )
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    monkeypatch.setattr(hga_component, "ollama_healthy", _ollama_down)
    scheduled = _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert [probe.label for probe in scheduled] == [
        "Ollama (http://ollama-fallback:11434)"
    ]


@pytest.mark.asyncio
async def test_setup_survives_a_malformed_fallback_ollama_url(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A malformed saved fallback URL fails its check; setup carries on."""
    broken_url = "http://[broken:11434"
    real_ollama_healthy = hga_component.ollama_healthy

    async def _check(hass_: Any, url: str, **kwargs: Any) -> bool:
        if url == broken_url:
            return await real_ollama_healthy(hass_, url, **kwargs)
        return False

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    del data.options[CONF_OLLAMA_URL]
    data.providers["ollama1"].data["settings"]["base_url"] = broken_url
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    monkeypatch.setattr(hga_component, "ollama_healthy", _check)
    scheduled = _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    _only_member(entry.runtime_data.chat_model)
    assert [probe.label for probe in scheduled] == ["Ollama (<invalid URL>)"]


@pytest.mark.asyncio
async def test_setup_describes_only_ollama_servers_a_chain_uses(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Startup diagnostics probe the healthy fallback, not the unused default.

    With a cloud primary the category URLs are the localhost default, which
    nothing uses; probing it logged a failure on every boot.
    """
    fallback_url = "http://ollama-fallback:11434"

    async def _only_fallback_up(_hass: Any, url: str, **_kwargs: Any) -> bool:
        return url == fallback_url

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    del data.options[CONF_OLLAMA_URL]
    data.providers["ollama1"].data["settings"]["base_url"] = fallback_url
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    monkeypatch.setattr(hga_component, "ollama_healthy", _only_fallback_up)
    server_info = AsyncMock()
    monkeypatch.setattr(hga_component, "_log_ollama_server_info", server_info)
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    server_info.assert_called_once()
    urls_by_category = server_info.call_args.args[1]
    assert set(urls_by_category.values()) == {fallback_url}
    # Not for embeddings: behind the OpenAI primary it is left out (#751).
    assert set(urls_by_category) == {
        "chat_fallback1",
        "vlm_fallback1",
        "summarization_fallback1",
    }


@pytest.mark.asyncio
async def test_setup_rechecks_a_down_ollama_embedding_head_once(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ollama heading embeddings on its own URL, down at setup: one probe."""

    async def _only_embedding_down(_hass: Any, url: str, **_kwargs: Any) -> bool:
        return url != "http://ollama-emb:11434"

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_EMBEDDING_MODEL_PROVIDER] = "ollama"
    data.options[CONF_OLLAMA_EMBEDDING_URL] = "http://ollama-emb:11434/"
    data.fallback_chains["embedding"] = [
        data.providers["ollama1"],
        data.providers["openai1"],
    ]
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    monkeypatch.setattr(hga_component, "ollama_healthy", _only_embedding_down)
    scheduled = _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert [probe.label for probe in scheduled] == ["Ollama (http://ollama-emb:11434)"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ollama_up", [True, False])
async def test_setup_describes_an_ollama_primary_only_when_it_answered(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    ollama_up: bool,  # noqa: FBT001
) -> None:
    """With Ollama as the chat primary, diagnostics cover it when it is up."""

    async def _ollama(*_args: Any, **_kwargs: Any) -> bool:
        return ollama_up

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_CHAT_MODEL_PROVIDER] = "ollama"
    data.fallback_chains["chat"] = [
        data.providers["ollama1"],
        data.providers["openai1"],
    ]
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    monkeypatch.setattr(hga_component, "ollama_healthy", _ollama)
    server_info = AsyncMock()
    monkeypatch.setattr(hga_component, "_log_ollama_server_info", server_info)
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    if not ollama_up:
        server_info.assert_not_called()
        return
    urls_by_category = server_info.call_args.args[1]
    assert urls_by_category["chat"] == "http://ollama"
    assert "chat_fallback1" not in urls_by_category


@pytest.mark.asyncio
async def test_no_embedding_provider_still_means_no_index(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    With nothing that can embed, no client is built at the default Ollama URL.

    The options keep the default "ollama" embedding provider even when no
    chain exists (an Anthropic-only install), and building it there would
    fail every write with nothing to explain why (#751 review).
    """

    async def _down(*_args: Any, **_kwargs: Any) -> bool:
        return False

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_EMBEDDING_MODEL_PROVIDER] = "ollama"
    del data.fallback_chains["embedding"]
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "ollama_healthy", _down)
    seen = _capture_index_model(monkeypatch)
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert "model" not in seen
    assert "No embeddings provider available" in caplog.text


@pytest.mark.asyncio
async def test_a_healthy_fallback_is_chosen_over_a_down_primary(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A down or rejecting primary is not tried before a fallback that answered.

    It would block the fallback: a stalled server never replies, and an
    auth error is not retried (#751 review).
    """
    fallback_url = "http://ollama-fallback:11434"

    async def _health(_hass: Any, url: str, **_kwargs: Any) -> bool:
        return url == fallback_url

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_EMBEDDING_MODEL_PROVIDER] = "ollama"
    data.providers["ollama1"].data["settings"]["base_url"] = "http://ollama"
    second = _second_ollama(fallback_url)
    data.providers[second.entry_id] = second
    data.fallback_chains["embedding"] = [data.providers["ollama1"], second]
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(hga_component, "configured_ollama_urls", configured_ollama_urls)
    monkeypatch.setattr(hga_component, "ollama_healthy", _health)
    monkeypatch.setattr(
        hga_component,
        "OllamaEmbeddings",
        lambda *_args, base_url, **_kwargs: FakeEmbeddings(f"ollama@{base_url}"),
    )
    seen = _capture_index_model(monkeypatch)
    _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    # No fallback in the chain: the primary alone is wrapped too, so its
    # errors are reported without a request header (h11 echoes a rejected key).
    assert len(data.captured_embedding_chain.get("chain", [])) <= 1
    assert cast("FakeEmbeddings", seen["model"].chain[0][0]).name == (
        f"ollama@{fallback_url}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "responses"), [("gpt-6-luna", True), ("gpt-5", False)]
)
async def test_setup_picks_the_openai_api_for_every_category(
    hass: Any, monkeypatch: pytest.MonkeyPatch, model: str, *, responses: bool
) -> None:
    """
    Every OpenAI model setup configures picks its API from the model.

    Chat, image analysis and summarization primaries, and an OpenAI chat
    fallback (_configured_cloud_model). A Responses model sends no
    temperature or top_p (Discussion #928); a Chat Completions model keeps them.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_OPENAI_CHAT_MODEL] = model
    data.options[CONF_OPENAI_VLM] = model
    data.options[CONF_OPENAI_SUMMARIZATION_MODEL] = model
    openai_fallback = ModelProviderConfig(
        entry_id="openai2",
        name="OpenAI Fallback",
        provider_type="openai",
        capabilities={"chat"},
        data={"settings": {"api_key": "sk-test", "chat_model": model}},
        deployment="cloud",
    )
    data.providers[openai_fallback.entry_id] = openai_fallback
    data.fallback_chains["chat"] = [
        data.providers["openai1"],
        openai_fallback,
        data.providers["ollama1"],
    ]
    _patch_setup_dependencies(hass, monkeypatch, data)

    result = await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert result is True
    runtime = entry.runtime_data
    chat_model = cast("FallbackChatModel", runtime.chat_model)
    configured = [
        cast("FakeConfiguredModel", chat_model.chain[0][0]),
        cast("FakeConfiguredModel", chat_model.chain[1][0]),
        cast(
            "FakeConfiguredModel", cast("FallbackVLM", runtime.vision_model).chain[0][0]
        ),
        cast(
            "FakeConfiguredModel",
            cast("FallbackChatModel", runtime.summarization_model).chain[0][0],
        ),
    ]
    for member in configured:
        assert member.base.name == "openai"
        config = member.config["configurable"]
        assert config["model_name"] == model
        assert config["use_responses_api"] is responses
        if responses:
            assert config["temperature"] is None
            assert config["top_p"] is None
        else:
            assert config["temperature"] is not None


def _openai(entry_id: str, name: str, key: str) -> ModelProviderConfig:
    return ModelProviderConfig(
        entry_id=entry_id,
        name=name,
        provider_type="openai",
        capabilities={"chat", "vlm", "summarization", "embedding"},
        data={"settings": {"api_key": key}},
        deployment="cloud",
    )


def _two_openai_accounts(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> tuple[FallbackSetupData, dict[str, str]]:
    """
    Two OpenAI providers, each with its own key (#970).

    Conversation and embeddings run on "Work", camera analysis and
    summarization on "Personal". The flat option key holds whichever the
    resolver wrote last, Personal's, as setup sees it.
    """
    work = _openai("work", "Work OpenAI", "sk-WORK")
    personal = _openai("personal", "Personal OpenAI", "sk-PERS")
    data = _fallback_setup_data()
    data.providers = {work.entry_id: work, personal.entry_id: personal}
    data.options[CONF_API_KEY] = "sk-PERS"
    data.fallback_chains = {
        "chat": [work, personal],
        "vlm": [personal],
        "summarization": [personal],
        "embedding": [work],
    }
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(
        hga_component,
        "build_openai_chat",
        lambda secret, **_kwargs: FakeRunnable(f"openai:{secret.get_secret_value()}"),
    )
    embedding_keys: dict[str, str] = {}

    def _embeddings(*_args: Any, api_key: Any = None, **_kwargs: Any) -> Any:
        embedding_keys["key"] = api_key.get_secret_value()
        return FakeEmbeddings("openai")

    monkeypatch.setattr(hga_component, "OpenAIEmbeddings", _embeddings)
    return data, embedding_keys


def _head(model: Any) -> Any:
    assert isinstance(model, (FallbackChatModel, FallbackVLM))
    return model.chain[0][0]


@pytest.mark.asyncio
async def test_each_category_uses_its_own_providers_key(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Two providers of one type no longer share the key written last (#970).

    Before, every category ran on the flat option key, so Work's requests were
    billed to Personal; and a fallback to the second account was no fallback.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    _, embedding_keys = _two_openai_accounts(hass, monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    chat = entry.runtime_data.chat_model
    assert _head(chat).base.name == "openai:sk-WORK"
    assert cast("Any", chat).chain[1][0].base.name == "openai:sk-PERS"
    assert _head(entry.runtime_data.vision_model).base.name == "openai:sk-PERS"
    assert _head(entry.runtime_data.summarization_model).base.name == ("openai:sk-PERS")
    assert embedding_keys["key"] == "sk-WORK"


@pytest.mark.asyncio
async def test_a_second_key_that_fails_is_rechecked_on_its_own(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each key is checked, and a failed one re-checked, by its provider (#970)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    _two_openai_accounts(hass, monkeypatch)
    checked: list[str] = []

    async def _openai_healthy(_hass: Any, key: Any, **_kwargs: Any) -> bool:
        checked.append(key)
        return key != "sk-WORK"

    monkeypatch.setattr(hga_component, "openai_healthy", _openai_healthy)
    scheduled = _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert sorted(checked) == ["sk-PERS", "sk-WORK"]
    assert [probe.label for probe in scheduled] == ["OpenAI (Work OpenAI)"]
    # Work's chat head is down; Personal, its fallback, still answers.
    chat = cast("Any", entry.runtime_data.chat_model)
    assert [member[0].base.name for member in chat.chain] == ["openai:sk-PERS"]


@pytest.mark.asyncio
async def test_two_openai_compatible_servers_each_get_their_own_client(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Conversation on one server, camera analysis on another (#970)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()

    def _server(entry_id: str, url: str, key: str) -> ModelProviderConfig:
        return ModelProviderConfig(
            entry_id=entry_id,
            name=entry_id,
            provider_type="openai_compatible",
            capabilities={"chat", "vlm"},
            data={"settings": {"base_url": url, "api_key": key}},
            deployment="edge",
        )

    chat_server = _server("chat-server", "http://chat/v1", "k1")
    vlm_server = _server("vlm-server", "http://vlm/v1", "k2")
    data.providers = {
        chat_server.entry_id: chat_server,
        vlm_server.entry_id: vlm_server,
    }
    data.fallback_chains = {"chat": [chat_server], "vlm": [vlm_server]}
    data.options.update(
        {
            CONF_CHAT_MODEL_PROVIDER: "openai_compatible",
            CONF_VLM_PROVIDER: "openai_compatible",
            # Written last: the camera analysis server's.
            CONF_OPENAI_COMPATIBLE_BASE_URL: "http://vlm/v1",
            CONF_OPENAI_COMPATIBLE_API_KEY: "k2",
        }
    )
    _patch_setup_dependencies(hass, monkeypatch, data)

    async def _healthy(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(hga_component, "openai_compatible_healthy", _healthy)

    def _chat_openai(*_args: Any, base_url: str = "", **_kwargs: Any) -> FakeRunnable:
        return FakeRunnable(base_url)

    monkeypatch.setattr(hga_component, "CompatibleChatOpenAI", _chat_openai)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert _head(entry.runtime_data.chat_model).base.name.startswith("http://chat")
    assert _head(entry.runtime_data.vision_model).base.name.startswith("http://vlm")


def _compatible(entry_id: str, url: str, key: str | None, caps: set[str]) -> Any:
    settings: dict[str, Any] = {"base_url": url}
    if key is not None:
        settings["api_key"] = key
    return ModelProviderConfig(
        entry_id=entry_id,
        name=entry_id,
        provider_type="openai_compatible",
        capabilities=caps,
        data={"settings": settings},
        deployment="edge",
    )


@pytest.mark.asyncio
async def test_a_provider_with_no_key_never_runs_on_anothers(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A keyless OpenAI provider is unavailable, not billed to Work (#970)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data, _ = _two_openai_accounts(hass, monkeypatch)
    keyless = ModelProviderConfig(
        entry_id="keyless",
        name="Keyless OpenAI",
        provider_type="openai",
        capabilities={"vlm"},
        data={"settings": {}},
        deployment="cloud",
    )
    data.providers[keyless.entry_id] = keyless
    data.options[CONF_API_KEY] = "sk-WORK"
    data.fallback_chains["vlm"] = [keyless]

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    vision = entry.runtime_data.vision_model
    assert not isinstance(vision, FallbackVLM), "the keyless head ran on a key"
    assert "'Keyless OpenAI' (openai) has no API key" in caplog.text


@pytest.mark.asyncio
async def test_an_empty_compatible_key_never_borrows_another_servers(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A server stored with an empty key is called with no key, not another's.

    The flat key is empty, and setup used to fill it from the first provider
    of the type that had one, sending server A's secret to server B (#970).
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    server_a = _compatible("a", "http://a/v1", "secret-a", {"vlm"})
    server_b = _compatible("b", "http://b/v1", "", {"chat"})
    data.providers = {server_a.entry_id: server_a, server_b.entry_id: server_b}
    data.fallback_chains = {"chat": [server_b], "vlm": [server_a]}
    data.options.update(
        {
            CONF_CHAT_MODEL_PROVIDER: "openai_compatible",
            CONF_VLM_PROVIDER: "openai_compatible",
            CONF_OPENAI_COMPATIBLE_BASE_URL: "http://b/v1",
            CONF_OPENAI_COMPATIBLE_API_KEY: "",
        }
    )
    _patch_setup_dependencies(hass, monkeypatch, data)
    probed: list[tuple[str, str]] = []

    async def _healthy(_hass: Any, url: str, key: str, **_kwargs: Any) -> bool:
        probed.append((url, key))
        return True

    monkeypatch.setattr(hga_component, "openai_compatible_healthy", _healthy)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert ("http://b/v1", "secret-a") not in probed
    assert ("http://b/v1", "none") in probed


@pytest.mark.asyncio
async def test_token_counting_uses_the_conversation_providers_gemini_key(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Conversation on Gemini A is counted on A, not the key written last (#970)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()

    def _gemini(entry_id: str, key: str) -> ModelProviderConfig:
        return ModelProviderConfig(
            entry_id=entry_id,
            name=entry_id,
            provider_type="gemini",
            capabilities={"chat", "vlm"},
            data={"settings": {"api_key": key}},
            deployment="cloud",
        )

    gemini_a, gemini_b = _gemini("a", "key-A"), _gemini("b", "key-B")
    data.providers = {gemini_a.entry_id: gemini_a, gemini_b.entry_id: gemini_b}
    data.fallback_chains = {"chat": [gemini_a], "vlm": [gemini_b]}
    data.options.update(
        {
            CONF_CHAT_MODEL_PROVIDER: "gemini",
            CONF_VLM_PROVIDER: "gemini",
            CONF_GEMINI_API_KEY: "key-B",
        }
    )
    _patch_setup_dependencies(hass, monkeypatch, data)

    async def _healthy(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(hga_component, "gemini_healthy", _healthy)

    def _chat_gemini(*_args: Any, google_api_key: Any = None, **_kwargs: Any) -> Any:
        return FakeRunnable(f"gemini:{google_api_key.get_secret_value()}")

    monkeypatch.setattr(hga_component, "ChatGoogleGenerativeAI", _chat_gemini)
    monkeypatch.setattr(
        hga_component,
        "GoogleGenerativeAIEmbeddings",
        lambda *_args, **_kwargs: FakeEmbeddings("gemini"),
    )

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert _head(entry.runtime_data.chat_model).base.name == "gemini:key-A"
    assert _head(entry.runtime_data.vision_model).base.name == "gemini:key-B"
    assert entry.runtime_data.options[CONF_GEMINI_API_KEY] == "key-A"


@pytest.mark.asyncio
async def test_token_counting_never_uses_another_key_for_a_keyless_head(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A keyless Gemini Conversation head leaves no key to count with (#970)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    keyless = ModelProviderConfig(
        entry_id="a",
        name="a",
        provider_type="gemini",
        capabilities={"chat"},
        data={"settings": {}},
        deployment="cloud",
    )
    data.providers = {keyless.entry_id: keyless}
    data.fallback_chains = {"chat": [keyless]}
    data.options.update(
        {CONF_CHAT_MODEL_PROVIDER: "gemini", CONF_GEMINI_API_KEY: "key-B"}
    )
    _patch_setup_dependencies(hass, monkeypatch, data)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert CONF_GEMINI_API_KEY not in entry.runtime_data.options


@pytest.mark.asyncio
async def test_a_keyless_embedding_provider_never_embeds_on_anothers_key(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Household memory is not embedded on Personal's key (#970)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data, embedding_keys = _two_openai_accounts(hass, monkeypatch)
    keyless = ModelProviderConfig(
        entry_id="keyless",
        name="Keyless OpenAI",
        provider_type="openai",
        capabilities={"embedding"},
        data={"settings": {}},
        deployment="cloud",
    )
    data.providers[keyless.entry_id] = keyless
    data.fallback_chains["embedding"] = [keyless]

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert embedding_keys == {}


@pytest.mark.asyncio
async def test_an_unused_type_key_is_not_rechecked(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The type's key, used by no chain, is not re-probed into a reload (#970).

    Server B is the chat fallback with its own client; server A, first of the
    type, is in no chain, so A coming back must not reload the entry.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    openai = next(iter(data.providers.values()))
    server_a = _compatible("a", "http://a/v1", "ka", {"chat"})
    server_b = _compatible("b", "http://b/v1", "kb", {"chat"})
    data.providers = {
        openai.entry_id: openai,
        server_a.entry_id: server_a,
        server_b.entry_id: server_b,
    }
    data.fallback_chains = {"chat": [openai, server_b]}
    _patch_setup_dependencies(hass, monkeypatch, data)

    async def _healthy(_hass: Any, url: str, *_args: Any, **_kwargs: Any) -> bool:
        return url != "http://a/v1"

    monkeypatch.setattr(hga_component, "openai_compatible_healthy", _healthy)
    scheduled = _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert scheduled == []


@pytest.mark.asyncio
async def test_two_compatible_servers_are_two_servers_for_the_gpu_gates(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Sentinel on a server of its own is isolated from chat's (#877, #970)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    chat_server = _compatible("chat", "http://chat:8000/v1", "kc", {"chat"})
    sentinel_server = _compatible("sentinel", "http://sent:8000/v1", "ks", {"chat"})
    data.providers = {
        chat_server.entry_id: chat_server,
        sentinel_server.entry_id: sentinel_server,
    }
    data.fallback_chains = {"chat": [chat_server], "sentinel": [sentinel_server]}
    data.options.update(
        {
            CONF_CHAT_MODEL_PROVIDER: "openai_compatible",
            CONF_SENTINEL_MODEL_PROVIDER: "openai_compatible",
            # Written last: Sentinel's.
            CONF_OPENAI_COMPATIBLE_BASE_URL: "http://sent:8000/v1",
            CONF_OPENAI_COMPATIBLE_API_KEY: "ks",
        }
    )
    data.deployments["sentinel"] = "edge"
    data.options[CONF_EXPLAIN_ENABLED] = True
    _patch_setup_dependencies(hass, monkeypatch, data)

    async def _healthy(*_args: Any, **_kwargs: Any) -> bool:
        return True

    def _chat_openai(*_args: Any, base_url: str = "", **_kwargs: Any) -> FakeRunnable:
        return FakeRunnable(base_url)

    explained: list[Any] = []

    def _explainer(model: Any, *_args: Any, **_kwargs: Any) -> Any:
        explained.append(model)
        return MagicMock()

    monkeypatch.setattr(hga_component, "openai_compatible_healthy", _healthy)
    monkeypatch.setattr(hga_component, "CompatibleChatOpenAI", _chat_openai)
    monkeypatch.setattr(hga_component, "LLMExplainer", _explainer)
    caplog.set_level("INFO")

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert "Sentinel Model runs on a server of its own" in caplog.text
    # Sentinel's model runs on its own server, Conversation on its own.
    assert _head(explained[0]).base.name.startswith("http://sent")
    assert _head(entry.runtime_data.chat_model).base.name.startswith("http://chat")


@pytest.mark.asyncio
async def test_a_second_anthropic_key_gets_its_own_client_left_open_on_unload(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A second key's SDK client is its own and primed, but never closed.

    langchain-anthropic gives every client one cached httpx transport, so
    closing one would close every Anthropic client in the process (#970).
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()

    def _anthropic(entry_id: str, key: str) -> ModelProviderConfig:
        return ModelProviderConfig(
            entry_id=entry_id,
            name=entry_id,
            provider_type="anthropic",
            capabilities={"chat", "vlm"},
            data={"settings": {"api_key": key}},
            deployment="cloud",
        )

    first, second = _anthropic("a", "key-A"), _anthropic("b", "key-B")
    data.providers = {first.entry_id: first, second.entry_id: second}
    data.fallback_chains = {"chat": [first], "vlm": [second]}
    data.options.update(
        {
            CONF_CHAT_MODEL_PROVIDER: "anthropic",
            CONF_VLM_PROVIDER: "anthropic",
            CONF_ANTHROPIC_API_KEY: "key-A",
        }
    )
    _patch_setup_dependencies(hass, monkeypatch, data)
    sdk_clients: dict[str, AsyncMock] = {}

    def _chat(*_args: Any, anthropic_api_key: Any = None, **_kwargs: Any) -> Any:
        key = anthropic_api_key.get_secret_value()
        runnable = FakeRunnable(f"anthropic:{key}")
        sdk_clients[key] = AsyncMock()
        cast("Any", runnable).shared_async_client = sdk_clients[key]
        return runnable

    async def _healthy(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(hga_component, "anthropic_healthy", _healthy)
    monkeypatch.setattr(hga_component, "SharedClientChatAnthropic", _chat)
    monkeypatch.setattr(hga_component, "async_prime_async_client", AsyncMock())

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert _head(entry.runtime_data.chat_model).base.name == "anthropic:key-A"
    assert _head(entry.runtime_data.vision_model).base.name == "anthropic:key-B"
    await entry._async_process_on_unload(hass)
    for sdk_client in sdk_clients.values():
        sdk_client.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_second_compatible_server_that_fails_is_rechecked(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A down second server is re-probed on its own and skipped meanwhile."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    chat_server = _compatible("chat-server", "http://chat/v1", "k1", {"chat"})
    vlm_server = _compatible("vlm-server", "http://vlm/v1", "k2", {"vlm"})
    data.providers = {
        chat_server.entry_id: chat_server,
        vlm_server.entry_id: vlm_server,
    }
    data.fallback_chains = {"chat": [chat_server], "vlm": [vlm_server]}
    data.options.update(
        {
            CONF_CHAT_MODEL_PROVIDER: "openai_compatible",
            CONF_VLM_PROVIDER: "openai_compatible",
            CONF_OPENAI_COMPATIBLE_BASE_URL: "http://vlm/v1",
            CONF_OPENAI_COMPATIBLE_API_KEY: "k2",
        }
    )
    _patch_setup_dependencies(hass, monkeypatch, data)

    async def _healthy(_hass: Any, url: str, *_args: Any, **_kwargs: Any) -> bool:
        return url != "http://chat/v1"

    monkeypatch.setattr(hga_component, "openai_compatible_healthy", _healthy)
    scheduled = _capture_recheck(monkeypatch)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert [p.label for p in scheduled] == ["OpenAI-compatible (http://chat/v1)"]
    assert not isinstance(entry.runtime_data.chat_model, FallbackChatModel)


def _configurable(model: Any, index: int) -> dict[str, Any]:
    """Return what setup configured for one member of a fallback chain."""
    member = cast("FakeConfiguredModel", model.chain[index][0])
    return member.config["configurable"]


@pytest.mark.asyncio
async def test_each_features_top_p_reaches_its_primary_and_fallback(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A Top P set per feature reaches that feature's models, and only theirs.

    Distinct values catch one feature's value on another's branch (#1000
    review): with nothing set, every branch still produced 1.0.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_CHAT_MODEL_TOP_P] = 0.91
    data.options[CONF_VLM_TOP_P] = 0.92
    data.options[CONF_SUMMARIZATION_MODEL_TOP_P] = 0.93
    _patch_setup_dependencies(hass, monkeypatch, data)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    runtime = entry.runtime_data
    for model, expected in (
        (runtime.chat_model, 0.91),
        (runtime.vision_model, 0.92),
        (runtime.summarization_model, 0.93),
    ):
        # The OpenAI primary and the Ollama fallback.
        assert _configurable(model, 0)["top_p"] == expected
        assert _configurable(model, 1)["top_p"] == expected


@pytest.mark.asyncio
async def test_an_empty_top_p_keeps_the_default_on_openai_and_ollama(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    _patch_setup_dependencies(hass, monkeypatch, data)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    chat_model = entry.runtime_data.chat_model
    assert _configurable(chat_model, 0)["top_p"] == 1.0
    assert _configurable(chat_model, 1)["top_p"] == 1.0


@pytest.mark.asyncio
async def test_a_gpt5_primary_gets_no_top_p(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GPT-5 on Chat Completions rejects any but the default (#1000 review)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_OPENAI_CHAT_MODEL] = "gpt-5"
    data.options[CONF_CHAT_MODEL_TOP_P] = 0.9
    _patch_setup_dependencies(hass, monkeypatch, data)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    chat_model = entry.runtime_data.chat_model
    assert _configurable(chat_model, 0)["top_p"] is None
    # The Ollama fallback still gets the value.
    assert _configurable(chat_model, 1)["top_p"] == 0.9


def _openai_compatible_chat_data() -> FallbackSetupData:
    """Return setup data with an OpenAI-compatible chat primary and fallback."""
    data = _fallback_setup_data()
    primary = ModelProviderConfig(
        entry_id="oc1",
        name="Local server",
        provider_type="openai_compatible",
        capabilities={"chat"},
        data={"settings": {"base_url": "http://oc/v1", "api_key": "oc-key"}},
        deployment="edge",
    )
    fallback = ModelProviderConfig(
        entry_id="oc2",
        name="Second server",
        provider_type="openai_compatible",
        capabilities={"chat"},
        data={
            "settings": {
                "base_url": "http://oc2/v1",
                "api_key": "oc2-key",
                "chat_model": "second-chat",
            }
        },
        deployment="edge",
    )
    data.providers[primary.entry_id] = primary
    data.providers[fallback.entry_id] = fallback
    data.fallback_chains["chat"] = [primary, fallback]
    data.options[CONF_CHAT_MODEL_PROVIDER] = "openai_compatible"
    data.options[CONF_OPENAI_COMPATIBLE_BASE_URL] = "http://oc/v1"
    data.options[CONF_OPENAI_COMPATIBLE_API_KEY] = "oc-key"
    data.options[CONF_OPENAI_COMPATIBLE_CHAT_MODEL] = "local-chat"
    return data


@pytest.mark.asyncio
@pytest.mark.parametrize("top_p", [None, 0.9])
async def test_an_openai_compatible_chain_sends_only_a_set_top_p(
    hass: Any, monkeypatch: pytest.MonkeyPatch, top_p: float | None
) -> None:
    """With none set, the server keeps the model's own value (vLLM's 0.95)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _openai_compatible_chat_data()
    if top_p is not None:
        data.options[CONF_CHAT_MODEL_TOP_P] = top_p
    _patch_setup_dependencies(hass, monkeypatch, data)

    async def _healthy(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(hga_component, "openai_compatible_healthy", _healthy)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    chat_model = entry.runtime_data.chat_model
    assert len(chat_model.chain) == 2
    for index in (0, 1):
        configurable = _configurable(chat_model, index)
        if top_p is None:
            assert "top_p" not in configurable
        else:
            assert configurable["top_p"] == top_p


@pytest.mark.asyncio
async def test_the_sentinel_top_p_reaches_its_primary_and_fallback(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sentinel's own Top P, not Conversation's, reaches its models (#1000)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    openai, ollama = data.fallback_chains["chat"]
    data.fallback_chains["sentinel"] = [openai, ollama]
    data.deployments["sentinel"] = "cloud"
    data.options[CONF_SENTINEL_MODEL_PROVIDER] = "openai"
    data.options[CONF_OPENAI_SENTINEL_MODEL] = "gpt-primary-sentinel"
    data.options[CONF_EXPLAIN_ENABLED] = True
    data.options[CONF_CHAT_MODEL_TOP_P] = 0.91
    data.options[CONF_SENTINEL_MODEL_TOP_P] = 0.94
    _patch_setup_dependencies(hass, monkeypatch, data)
    explained: list[Any] = []

    def _explainer(model: Any, *_args: Any, **_kwargs: Any) -> Any:
        explained.append(model)
        return MagicMock()

    monkeypatch.setattr(hga_component, "LLMExplainer", _explainer)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    sentinel_model = explained[0]
    assert _configurable(sentinel_model, 0)["model_name"] == "gpt-primary-sentinel"
    assert _configurable(sentinel_model, 0)["top_p"] == 0.94
    assert _configurable(sentinel_model, 1)["top_p"] == 0.94


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("category", "provider_key", "model_key", "top_p_key", "runtime_attr"),
    [
        (
            "vlm",
            CONF_VLM_PROVIDER,
            CONF_OPENAI_COMPATIBLE_VLM,
            CONF_VLM_TOP_P,
            "vision_model",
        ),
        (
            "summarization",
            CONF_SUMMARIZATION_MODEL_PROVIDER,
            CONF_OPENAI_COMPATIBLE_SUMMARIZATION_MODEL,
            CONF_SUMMARIZATION_MODEL_TOP_P,
            "summarization_model",
        ),
    ],
)
@pytest.mark.parametrize("top_p", [None, 0.92])
async def test_an_openai_compatible_feature_sends_only_its_own_set_top_p(  # noqa: PLR0913
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    category: str,
    provider_key: str,
    model_key: str,
    top_p_key: str,
    runtime_attr: str,
    top_p: float | None,
) -> None:
    """
    Camera analysis and summarization on an OpenAI-compatible chain (#1000).

    Conversation's Top P is set to another value, so a branch that read the
    wrong feature's value, or the 1.0 default, fails.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _openai_compatible_chat_data()
    data.fallback_chains[category] = list(data.fallback_chains["chat"])
    data.deployments[category] = "edge"
    data.options[provider_key] = "openai_compatible"
    data.options[model_key] = f"local-{category}"
    data.options[CONF_CHAT_MODEL_TOP_P] = 0.5
    if top_p is not None:
        data.options[top_p_key] = top_p
    _patch_setup_dependencies(hass, monkeypatch, data)

    async def _healthy(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(hga_component, "openai_compatible_healthy", _healthy)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    model = getattr(entry.runtime_data, runtime_attr)
    assert len(model.chain) == 2
    assert _configurable(model, 0)["model_name"] == f"local-{category}"
    for index in (0, 1):
        configurable = _configurable(model, index)
        if top_p is None:
            assert "top_p" not in configurable
        else:
            assert configurable["top_p"] == top_p


@pytest.mark.asyncio
async def test_an_unconfigured_provider_type_logs_no_startup_warning(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    No Gemini key and no OpenAI-compatible URL: nothing to warn about.

    Each type's check warned about its missing setting on every startup, which
    read as a misconfiguration on an install that never used the type (#1018).
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    _patch_setup_dependencies(hass, monkeypatch, data)
    # The real checks, which return early on a missing setting.
    monkeypatch.setattr(hga_component, "gemini_healthy", utils.gemini_healthy)
    monkeypatch.setattr(
        hga_component, "openai_compatible_healthy", utils.openai_compatible_healthy
    )
    caplog.set_level("DEBUG")

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    skipped = [r for r in caplog.records if "health check skipped" in r.message]
    assert len(skipped) == 2
    assert all(r.levelname == "DEBUG" for r in skipped)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "check",
    [utils.openai_healthy, utils.gemini_healthy, utils.openai_compatible_healthy],
)
async def test_a_check_with_nothing_configured_logs_at_debug(
    hass: Any, caplog: pytest.LogCaptureFixture, check: Any
) -> None:
    """A type nobody set up is not a warning (#1018)."""
    caplog.set_level("DEBUG")

    assert await check(hass, "") is False

    assert [r.levelname for r in caplog.records] == ["DEBUG"]


@pytest.mark.asyncio
async def test_setup_reads_ollama_thinking_before_configuring_models(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Capabilities are read from the healthy servers before any model is bound (#1141).

    reasoning_field reads what the load learned, so a call made before it
    would go by the model name again and leave reasoning Off ignored.
    """
    fallback_url = "http://ollama-fallback:11434"
    events: list[tuple[str, Any]] = []

    async def _only_primary_up(_hass: Any, url: str, **_kwargs: Any) -> bool:
        return url == "http://ollama"

    async def _load(_hass: Any, urls: Any, **_kwargs: Any) -> None:
        events.append(("load", list(urls)))

    real_reasoning_field = hga_component.reasoning_field

    def _reasoning_field(**kwargs: Any) -> Any:
        events.append(("reasoning_field", kwargs.get("base_url")))
        return real_reasoning_field(**kwargs)

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_CHAT_MODEL_PROVIDER] = "ollama"
    _patch_setup_dependencies(hass, monkeypatch, data)
    monkeypatch.setattr(
        hga_component,
        "configured_ollama_urls",
        lambda *_args, **_kwargs: ["http://ollama", fallback_url],
    )
    monkeypatch.setattr(hga_component, "ollama_healthy", _only_primary_up)
    monkeypatch.setattr(hga_component, "async_load_ollama_thinking", _load)
    monkeypatch.setattr(hga_component, "reasoning_field", _reasoning_field)

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert events[0] == ("load", ["http://ollama"])
    assert [kind for kind, _ in events].count("load") == 1
    calls = [url for kind, url in events if kind == "reasoning_field"]
    assert calls
    assert "http://ollama" in calls
    # Every call names its server, or the report is never consulted.
    assert all(calls)


def _former_defaults_only(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    """Let setup learn that *url* holds only the pre-3.47.0 defaults."""

    async def _load(_hass: Any, _urls: Any, **_kwargs: Any) -> None:
        utils._OLLAMA_INSTALLED[utils._ollama_server_key(url)] = frozenset(
            {"gpt-oss:latest", "qwen3-vl:8b", "qwen3:8b", "qwen3:4b"}
        )

    monkeypatch.setattr(hga_component, "async_load_ollama_thinking", _load)


@pytest.mark.asyncio
async def test_a_cloud_features_ollama_fallback_keeps_the_model_it_has(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A fallback of another type saves no model name, so the default runs (#1107).

    When the default changed, a server holding only the earlier one would
    have been asked for a model it lacks, and the fallback would always fail.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.providers["ollama1"].data["settings"] = {"base_url": "http://ollama"}
    _patch_setup_dependencies(hass, monkeypatch, data)
    _former_defaults_only(monkeypatch, "http://ollama")

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    chat = entry.runtime_data.chat_model
    assert isinstance(chat, FallbackChatModel)
    fallback = cast("FakeConfiguredModel", chat.chain[1][0])
    assert fallback.config["configurable"]["model"] == "gpt-oss"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("unnamed", "expected"), [({"chat"}, "gpt-oss"), (set(), "qwen3.8")]
)
async def test_only_an_unsaved_ollama_model_falls_back_to_the_former_default(
    hass: Any, monkeypatch: pytest.MonkeyPatch, unnamed: set[str], expected: str
) -> None:
    """A model name the user saved is run as saved, pulled or not (#1107)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    data.options[CONF_CHAT_MODEL_PROVIDER] = "ollama"
    data.options[CONF_OLLAMA_CHAT_MODEL] = RECOMMENDED_OLLAMA_CHAT_MODEL
    data.fallback_chains["chat"] = [data.providers["ollama1"]]
    _patch_setup_dependencies(hass, monkeypatch, data)
    _former_defaults_only(monkeypatch, "http://ollama")
    monkeypatch.setattr(
        hga_component, "unnamed_ollama_categories", lambda _entry: unnamed
    )

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    chat = cast("FakeConfiguredModel", _only_member(entry.runtime_data.chat_model))
    assert chat.config["configurable"]["model"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("category", "model_key"),
    [
        ("vlm", CONF_OLLAMA_VLM),
        ("summarization", CONF_OLLAMA_SUMMARIZATION_MODEL),
        ("sentinel", CONF_OLLAMA_SENTINEL_MODEL),
    ],
)
async def test_each_unnamed_category_asks_its_own_server(
    hass: Any, monkeypatch: pytest.MonkeyPatch, category: str, model_key: str
) -> None:
    """Only the category's own server decides which default it runs (#1107)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _fallback_setup_data()
    own = f"http://{category}-server:11434"
    data.options[OLLAMA_CATEGORY_URL_KEYS[category]] = own
    _patch_setup_dependencies(hass, monkeypatch, data)
    _former_defaults_only(monkeypatch, own)
    monkeypatch.setattr(
        hga_component, "unnamed_ollama_categories", lambda _entry: {category, "chat"}
    )

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    options = entry.runtime_data.options
    assert options[model_key] == FORMER_OLLAMA_MODELS[category]
    assert options[CONF_OLLAMA_CHAT_MODEL] == RECOMMENDED_OLLAMA_CHAT_MODEL


@pytest.mark.asyncio
async def test_an_ollama_backup_picks_its_own_default(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A default chosen for the primary's server is not the backup's (#1107).

    The backup inherits the model a feature names (#1022), but with none
    named it was asked for the primary's default, which it may not have.
    """
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    data = _ollama_primary_with_a_second_server()
    _patch_setup_dependencies(hass, monkeypatch, data)
    _capture_recheck(monkeypatch)
    _former_defaults_only(monkeypatch, "http://mac-mini:11434")
    monkeypatch.setattr(
        hga_component, "unnamed_ollama_categories", lambda _entry: {"chat"}
    )

    assert await cast("Any", hga_component).async_setup_entry(hass, entry)

    chat = entry.runtime_data.chat_model
    assert isinstance(chat, FallbackChatModel)
    primary, backup = (
        cast("FakeConfiguredModel", member[0]).config["configurable"]
        for member in chat.chain
    )
    assert primary["model"] == RECOMMENDED_OLLAMA_CHAT_MODEL
    assert backup["model"] == "gpt-oss"
    # The rest of the primary's settings still carry over.
    assert backup["num_ctx"] == 8192
