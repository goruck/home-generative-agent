"""Helpers for resolving configuration subentries and legacy options."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from functools import cache
from typing import TYPE_CHECKING, Any

from homeassistant.const import (
    CONF_API_KEY,
    CONF_HOST,
    CONF_PASSWORD,
    CONF_PORT,
    CONF_USERNAME,
)

from ..const import (  # noqa: TID252
    CONF_ANTHROPIC_API_KEY,
    CONF_CHAT_MODEL_PROVIDER,
    CONF_CHAT_REASONING,
    CONF_CHAT_REASONING_BUDGET,
    CONF_CHAT_REASONING_BY_MODEL,
    CONF_DB_NAME,
    CONF_DB_PARAMS,
    CONF_DB_URI,
    CONF_EMBEDDING_MODEL_PROVIDER,
    CONF_EXPLAIN_ENABLED,
    CONF_FEATURE_FALLBACK_PROVIDER_IDS,
    CONF_FEATURE_MODEL,
    CONF_FEATURE_MODEL_CONTEXT_SIZE,
    CONF_FEATURE_MODEL_KEEPALIVE,
    CONF_FEATURE_MODEL_NAME,
    CONF_FEATURE_MODEL_REASONING,
    CONF_FEATURE_MODEL_REASONING_BUDGET,
    CONF_FEATURE_MODEL_REASONING_BY_MODEL,
    CONF_FEATURE_MODEL_TEMPERATURE,
    CONF_FEATURE_MODEL_TOP_P,
    CONF_FEATURE_PROVIDER_DEPLOYMENT,
    CONF_GEMINI_API_KEY,
    CONF_GEMINI_CHAT_MODEL,
    CONF_GEMINI_EMBEDDING_MODEL,
    CONF_GEMINI_SUMMARIZATION_MODEL,
    CONF_GEMINI_VLM,
    CONF_NOTIFY_SERVICE,
    CONF_OLLAMA_CHAT_CONTEXT_SIZE,
    CONF_OLLAMA_CHAT_KEEPALIVE,
    CONF_OLLAMA_CHAT_MODEL,
    CONF_OLLAMA_CHAT_URL,
    CONF_OLLAMA_EMBEDDING_KEEPALIVE,
    CONF_OLLAMA_EMBEDDING_MODEL,
    CONF_OLLAMA_EMBEDDING_URL,
    CONF_OLLAMA_REASONING,
    CONF_OLLAMA_SENTINEL_CONTEXT_SIZE,
    CONF_OLLAMA_SENTINEL_KEEPALIVE,
    CONF_OLLAMA_SENTINEL_URL,
    CONF_OLLAMA_SUMMARIZATION_CONTEXT_SIZE,
    CONF_OLLAMA_SUMMARIZATION_KEEPALIVE,
    CONF_OLLAMA_SUMMARIZATION_MODEL,
    CONF_OLLAMA_SUMMARIZATION_URL,
    CONF_OLLAMA_URL,
    CONF_OLLAMA_VLM,
    CONF_OLLAMA_VLM_CONTEXT_SIZE,
    CONF_OLLAMA_VLM_KEEPALIVE,
    CONF_OLLAMA_VLM_URL,
    CONF_OPENAI_CHAT_MODEL,
    CONF_OPENAI_COMPATIBLE_API_KEY,
    CONF_OPENAI_COMPATIBLE_BASE_URL,
    CONF_OPENAI_COMPATIBLE_EMBEDDING_API_KEY,
    CONF_OPENAI_COMPATIBLE_EMBEDDING_DIMS,
    CONF_OPENAI_COMPATIBLE_EMBEDDING_URL,
    CONF_OPENAI_EMBEDDING_MODEL,
    CONF_OPENAI_SUMMARIZATION_MODEL,
    CONF_OPENAI_VLM,
    CONF_SENTINEL_APPLIANCE_DURATION_MIN,
    CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W,
    CONF_SENTINEL_AUTH_IP_RETENTION_DAYS,
    CONF_SENTINEL_AUTO_EXEC_CANARY_MODE,
    CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES,
    CONF_SENTINEL_AUTO_EXECUTE_MAX_ACTIONS_PER_HOUR,
    CONF_SENTINEL_AUTO_EXECUTION_ENABLED,
    CONF_SENTINEL_AUTONOMY_LEVEL,
    CONF_SENTINEL_AWAY_PLUG_DELAY_MIN,
    CONF_SENTINEL_AWAY_PLUGS,
    CONF_SENTINEL_BASELINE_DOW_MIN_SAMPLES,
    CONF_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT,
    CONF_SENTINEL_BASELINE_ENABLED,
    CONF_SENTINEL_BASELINE_FRESHNESS_THRESHOLD_SECONDS,
    CONF_SENTINEL_BASELINE_MAX_SAMPLES,
    CONF_SENTINEL_BASELINE_MIN_SAMPLES,
    CONF_SENTINEL_BASELINE_SUSTAINED_MINUTES,
    CONF_SENTINEL_BASELINE_UPDATE_INTERVAL_MINUTES,
    CONF_SENTINEL_BASELINE_WEEKLY_PATTERNS,
    CONF_SENTINEL_CAMERA_ENTRY_LINKS,
    CONF_SENTINEL_COOLDOWN_MINUTES,
    CONF_SENTINEL_DAILY_DIGEST_ENABLED,
    CONF_SENTINEL_DAILY_DIGEST_TIME,
    CONF_SENTINEL_DISCOVERY_ENABLED,
    CONF_SENTINEL_DISCOVERY_INTERVAL_SECONDS,
    CONF_SENTINEL_DISCOVERY_MAX_RECORDS,
    CONF_SENTINEL_ENABLED,
    CONF_SENTINEL_ENTITY_COOLDOWN_MINUTES,
    CONF_SENTINEL_HA_TOKEN_STALE_DAYS,
    CONF_SENTINEL_INTERVAL_SECONDS,
    CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH,
    CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT,
    CONF_SENTINEL_NETWORK_AUDIT_SHARE_DETAILS,
    CONF_SENTINEL_NETWORK_ENABLED,
    CONF_SENTINEL_NETWORK_GUEST_IDLE_DAYS,
    CONF_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN,
    CONF_SENTINEL_NETWORK_UNKNOWN_DEVICE_GRACE_MIN,
    CONF_SENTINEL_OUTDOOR_TEMPERATURE_ENTITY,
    CONF_SENTINEL_PENDING_PROMPT_TTL_MINUTES,
    CONF_SENTINEL_PERSISTENT_RECORD,
    CONF_SENTINEL_QUIET_HOURS_END,
    CONF_SENTINEL_QUIET_HOURS_SEVERITIES,
    CONF_SENTINEL_QUIET_HOURS_START,
    CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE,
    CONF_SENTINEL_RESPONSE_LANGUAGE,
    CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS,
    CONF_SENTINEL_RUNTIME_OVERRIDE_TTL_MINUTES,
    CONF_SENTINEL_TRIAGE_ENABLED,
    CONF_SENTINEL_TRIAGE_MAX_PER_RUN,
    CONF_SENTINEL_TRIAGE_TIMEOUT_SECONDS,
    CONF_SUMMARIZATION_MODEL_PROVIDER,
    CONF_VLM_PROVIDER,
    FEATURE_CATEGORY_MAP,
    MODEL_CATEGORY_SPECS,
    RECOMMENDED_DB_HOST,
    RECOMMENDED_DB_NAME,
    RECOMMENDED_DB_PARAMS,
    RECOMMENDED_DB_PASSWORD,
    RECOMMENDED_DB_PORT,
    RECOMMENDED_DB_USERNAME,
    RECOMMENDED_EXPLAIN_ENABLED,
    RECOMMENDED_GEMINI_CHAT_MODEL,
    RECOMMENDED_GEMINI_EMBEDDING_MODEL,
    RECOMMENDED_GEMINI_SUMMARIZATION_MODEL,
    RECOMMENDED_GEMINI_VLM,
    RECOMMENDED_OLLAMA_CHAT_KEEPALIVE,
    RECOMMENDED_OLLAMA_CONTEXT_SIZE,
    RECOMMENDED_OLLAMA_EMBEDDING_MODEL,
    RECOMMENDED_OLLAMA_SUMMARIZATION_KEEPALIVE,
    RECOMMENDED_OLLAMA_URL,
    RECOMMENDED_OLLAMA_VLM_KEEPALIVE,
    RECOMMENDED_OLLAMA_VLM_URL,
    RECOMMENDED_OPENAI_CHAT_MODEL,
    RECOMMENDED_OPENAI_EMBEDDING_MODEL,
    RECOMMENDED_OPENAI_SUMMARIZATION_MODEL,
    RECOMMENDED_OPENAI_VLM,
    RECOMMENDED_SENTINEL_APPLIANCE_DURATION_MIN,
    RECOMMENDED_SENTINEL_APPLIANCE_POWER_THRESHOLD_W,
    RECOMMENDED_SENTINEL_AUTH_IP_RETENTION_DAYS,
    RECOMMENDED_SENTINEL_AUTONOMY_LEVEL,
    RECOMMENDED_SENTINEL_AWAY_PLUG_DELAY_MIN,
    RECOMMENDED_SENTINEL_AWAY_PLUGS,
    RECOMMENDED_SENTINEL_BASELINE_DOW_MIN_SAMPLES,
    RECOMMENDED_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT,
    RECOMMENDED_SENTINEL_BASELINE_ENABLED,
    RECOMMENDED_SENTINEL_BASELINE_FRESHNESS_THRESHOLD_SECONDS,
    RECOMMENDED_SENTINEL_BASELINE_MAX_SAMPLES,
    RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES,
    RECOMMENDED_SENTINEL_BASELINE_SUSTAINED_MINUTES,
    RECOMMENDED_SENTINEL_BASELINE_UPDATE_INTERVAL_MINUTES,
    RECOMMENDED_SENTINEL_BASELINE_WEEKLY_PATTERNS,
    RECOMMENDED_SENTINEL_CAMERA_ENTRY_LINKS,
    RECOMMENDED_SENTINEL_COOLDOWN_MINUTES,
    RECOMMENDED_SENTINEL_DAILY_DIGEST_ENABLED,
    RECOMMENDED_SENTINEL_DAILY_DIGEST_TIME,
    RECOMMENDED_SENTINEL_DISCOVERY_ENABLED,
    RECOMMENDED_SENTINEL_DISCOVERY_INTERVAL_SECONDS,
    RECOMMENDED_SENTINEL_DISCOVERY_MAX_RECORDS,
    RECOMMENDED_SENTINEL_ENABLED,
    RECOMMENDED_SENTINEL_ENTITY_COOLDOWN_MINUTES,
    RECOMMENDED_SENTINEL_HA_TOKEN_STALE_DAYS,
    RECOMMENDED_SENTINEL_INTERVAL_SECONDS,
    RECOMMENDED_SENTINEL_NETWORK_AUDIT_SHARE_DETAILS,
    RECOMMENDED_SENTINEL_NETWORK_ENABLED,
    RECOMMENDED_SENTINEL_NETWORK_GUEST_IDLE_DAYS,
    RECOMMENDED_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN,
    RECOMMENDED_SENTINEL_NETWORK_UNKNOWN_DEVICE_GRACE_MIN,
    RECOMMENDED_SENTINEL_OUTDOOR_TEMPERATURE_ENTITY,
    RECOMMENDED_SENTINEL_PENDING_PROMPT_TTL_MINUTES,
    RECOMMENDED_SENTINEL_PERSISTENT_RECORD,
    RECOMMENDED_SENTINEL_QUIET_HOURS_SEVERITIES,
    RECOMMENDED_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE,
    RECOMMENDED_SENTINEL_RESPONSE_LANGUAGE,
    RECOMMENDED_SENTINEL_RULE_ENTITY_EXCLUSIONS,
    RECOMMENDED_SENTINEL_RUNTIME_OVERRIDE_TTL_MINUTES,
    RECOMMENDED_SENTINEL_TRIAGE_ENABLED,
    RECOMMENDED_SENTINEL_TRIAGE_MAX_PER_RUN,
    RECOMMENDED_SENTINEL_TRIAGE_TIMEOUT_SECONDS,
    SUBENTRY_TYPE_DATABASE,
    SUBENTRY_TYPE_FEATURE,
    SUBENTRY_TYPE_MODEL_PROVIDER,
    SUBENTRY_TYPE_SENTINEL,
)
from ..sentinel.autonomy import (  # noqa: TID252
    actions_per_hour,
    allowed_action_services,
    dry_run,
)
from .db_utils import build_postgres_uri
from .subentry_types import FeatureConfig, ModelProviderConfig, ProviderType

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry, ConfigSubentry

LOGGER = logging.getLogger(__name__)

# Deployment defaults by provider type.
# openai_compatible defaults to "edge" because it is currently only exposed
# under the Edge path in the config flow and is commonly used for LM Studio,
# vLLM, or other locally hosted servers.
_DEPLOYMENT_DEFAULTS: dict[str, str] = {
    "ollama": "edge",
    "openai": "cloud",
    "gemini": "cloud",
    "openai_compatible": "edge",
    "anthropic": "cloud",
    "triton": "edge",
    "docker_runner": "edge",
}


def _deployment_for(provider_type: str, data: dict[str, Any]) -> str:
    """Return deployment value, preferring explicit data over provider-type default."""
    stored = data.get("deployment")
    if isinstance(stored, str) and stored in ("edge", "cloud"):
        return stored
    return _DEPLOYMENT_DEFAULTS.get(provider_type, "edge")


def _options_for(entry: ConfigEntry) -> dict[str, Any]:
    """Merge entry data + options for convenience."""
    return {**entry.data, **entry.options}


def _model_key_for(cat: str, provider: str) -> str | None:
    """Return the model option key for a category/provider pair."""
    spec = MODEL_CATEGORY_SPECS.get(cat)
    if not spec:
        return None
    return spec.get("model_keys", {}).get(provider)


_SPEC_PROVIDER_TYPES: frozenset[str] | None = None


def _spec_provider_types() -> frozenset[str]:
    """Return every provider type MODEL_CATEGORY_SPECS knows about."""
    global _SPEC_PROVIDER_TYPES  # noqa: PLW0603
    if _SPEC_PROVIDER_TYPES is None:
        known: set[str] = set()
        for spec in MODEL_CATEGORY_SPECS.values():
            providers = spec.get("providers", {})
            if isinstance(providers, Mapping):
                known.update(str(name) for name in providers)
        _SPEC_PROVIDER_TYPES = frozenset(known)
    return _SPEC_PROVIDER_TYPES


def _provider_supports_category(provider: ModelProviderConfig, category: str) -> bool:
    """
    Return False only when the provider's type is known NOT to serve *category*.

    A feature's model_provider_id keeps pointing at the same subentry after a
    reconfigure changes that provider's type, and unlike the automatic-selection
    path an explicit pin was never checked against the provider at all. This is
    that missing check, and MODEL_CATEGORY_SPECS is its authority (Anthropic,
    for example, has no embeddings endpoint).

    An unrecognised category or provider type fails OPEN. A type the specs have
    never heard of - "triton" and "docker_runner" are declared in ProviderType
    and given deployment defaults but appear in no category - must not lose
    every category to a guard that cannot describe it.
    """
    spec = MODEL_CATEGORY_SPECS.get(category)
    if spec is None:
        return True
    providers = spec.get("providers", {})
    if not isinstance(providers, Mapping):
        return True
    if provider.provider_type not in _spec_provider_types():
        return True
    return provider.provider_type in providers


def _feature_chain(
    feature: FeatureConfig,
    providers_by_id: Mapping[str, ModelProviderConfig],
    category: str,
) -> list[ModelProviderConfig]:
    """
    Return the feature's provider chain in the order the user configured it.

    The user's own order is assembled first - pin, then their fallbacks - and
    only then is anything that cannot serve *category* dropped, so an incapable
    pin promotes their next ranked choice rather than discarding the list.

    A pin naming a deleted provider (#1118) is skipped like an incapable one,
    so the user's ranked fallbacks still come before automatic selection.

    An empty result means nothing the user ranked can serve the category, and
    the caller falls back to automatic selection. Callers must not do that
    themselves - see _resolve_category_providers, which owns the whole
    decision so the three resolvers cannot disagree.
    """
    if not feature.model_provider_id:
        return []
    pinned = providers_by_id.get(feature.model_provider_id)
    candidates = [pinned] if pinned else []
    for fb_id in feature.fallback_provider_ids or []:
        fb = providers_by_id.get(fb_id)
        if (
            fb
            and all(fb.entry_id != c.entry_id for c in candidates)
            and category in fb.capabilities
        ):
            candidates.append(fb)
    return [c for c in candidates if _provider_supports_category(c, category)]


def _coerce_capabilities(raw: Any) -> set[str]:
    """Safely coerce stored capabilities to a set of strings."""
    if not raw:
        return set()
    try:
        return {str(c) for c in raw}
    except (TypeError, ValueError):
        return set()


def with_implied_capabilities(capabilities: set[str]) -> set[str]:
    """
    Return *capabilities* plus the categories they imply.

    Sentinel's triage, discovery and explanation calls are chat calls (#866),
    so every provider stored before the category existed qualifies without a
    migration.
    """
    caps = set(capabilities)
    if "chat" in caps:
        caps.add("sentinel")
    return caps


def get_database_subentry(
    _hass: Any, config_entry: ConfigEntry
) -> ConfigSubentry | None:
    """Return the database subentry if present."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type == SUBENTRY_TYPE_DATABASE:
            return subentry
    return None


def build_database_uri_from_entry(entry: ConfigEntry) -> str | None:
    """
    Return the configured database URI.

    Prefers the database subentry, then falls back to legacy CONF_DB_URI or
    discrete database fields.
    """
    opts = _options_for(entry)
    db_subentry = get_database_subentry(None, entry)
    if db_subentry:
        return build_postgres_uri(dict(db_subentry.data))

    if uri := opts.get(CONF_DB_URI):
        return str(uri)

    required = (CONF_DB_NAME, CONF_USERNAME, CONF_PASSWORD, CONF_HOST, CONF_PORT)
    if any(k not in opts for k in required):
        return None

    return build_postgres_uri(
        {
            CONF_USERNAME: opts.get(CONF_USERNAME, RECOMMENDED_DB_USERNAME),
            CONF_PASSWORD: opts.get(CONF_PASSWORD, RECOMMENDED_DB_PASSWORD),
            CONF_HOST: opts.get(CONF_HOST, RECOMMENDED_DB_HOST),
            CONF_PORT: opts.get(CONF_PORT, RECOMMENDED_DB_PORT),
            CONF_DB_NAME: opts.get(CONF_DB_NAME, RECOMMENDED_DB_NAME),
            CONF_DB_PARAMS: opts.get(CONF_DB_PARAMS, RECOMMENDED_DB_PARAMS),
        }
    )


def get_sentinel_subentry(
    _hass: Any, config_entry: ConfigEntry
) -> ConfigSubentry | None:
    """Return the sentinel subentry if present."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type == SUBENTRY_TYPE_SENTINEL:
            return subentry
    return None


def _apply_sentinel_options(
    options: dict[str, Any], sentinel_subentry: ConfigSubentry | None
) -> None:
    """Overlay sentinel options from subentry data with deterministic defaults."""
    sentinel_defaults: dict[str, Any] = {
        CONF_SENTINEL_ENABLED: RECOMMENDED_SENTINEL_ENABLED,
        CONF_SENTINEL_INTERVAL_SECONDS: RECOMMENDED_SENTINEL_INTERVAL_SECONDS,
        CONF_SENTINEL_COOLDOWN_MINUTES: RECOMMENDED_SENTINEL_COOLDOWN_MINUTES,
        CONF_SENTINEL_ENTITY_COOLDOWN_MINUTES: (
            RECOMMENDED_SENTINEL_ENTITY_COOLDOWN_MINUTES
        ),
        CONF_SENTINEL_PENDING_PROMPT_TTL_MINUTES: (
            RECOMMENDED_SENTINEL_PENDING_PROMPT_TTL_MINUTES
        ),
        CONF_SENTINEL_DISCOVERY_ENABLED: RECOMMENDED_SENTINEL_DISCOVERY_ENABLED,
        CONF_SENTINEL_DISCOVERY_INTERVAL_SECONDS: (
            RECOMMENDED_SENTINEL_DISCOVERY_INTERVAL_SECONDS
        ),
        CONF_SENTINEL_DISCOVERY_MAX_RECORDS: RECOMMENDED_SENTINEL_DISCOVERY_MAX_RECORDS,
        CONF_SENTINEL_TRIAGE_ENABLED: RECOMMENDED_SENTINEL_TRIAGE_ENABLED,
        CONF_SENTINEL_TRIAGE_TIMEOUT_SECONDS: (
            RECOMMENDED_SENTINEL_TRIAGE_TIMEOUT_SECONDS
        ),
        CONF_SENTINEL_TRIAGE_MAX_PER_RUN: RECOMMENDED_SENTINEL_TRIAGE_MAX_PER_RUN,
        CONF_EXPLAIN_ENABLED: RECOMMENDED_EXPLAIN_ENABLED,
        CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: (
            RECOMMENDED_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE
        ),
        CONF_SENTINEL_BASELINE_ENABLED: RECOMMENDED_SENTINEL_BASELINE_ENABLED,
        CONF_SENTINEL_BASELINE_UPDATE_INTERVAL_MINUTES: (
            RECOMMENDED_SENTINEL_BASELINE_UPDATE_INTERVAL_MINUTES
        ),
        CONF_SENTINEL_BASELINE_FRESHNESS_THRESHOLD_SECONDS: (
            RECOMMENDED_SENTINEL_BASELINE_FRESHNESS_THRESHOLD_SECONDS
        ),
        CONF_SENTINEL_BASELINE_MIN_SAMPLES: RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES,
        CONF_SENTINEL_BASELINE_MAX_SAMPLES: RECOMMENDED_SENTINEL_BASELINE_MAX_SAMPLES,
        CONF_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT: (
            RECOMMENDED_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT
        ),
        CONF_SENTINEL_BASELINE_SUSTAINED_MINUTES: (
            RECOMMENDED_SENTINEL_BASELINE_SUSTAINED_MINUTES
        ),
        CONF_SENTINEL_BASELINE_WEEKLY_PATTERNS: (
            RECOMMENDED_SENTINEL_BASELINE_WEEKLY_PATTERNS
        ),
        CONF_SENTINEL_BASELINE_DOW_MIN_SAMPLES: (
            RECOMMENDED_SENTINEL_BASELINE_DOW_MIN_SAMPLES
        ),
        CONF_SENTINEL_CAMERA_ENTRY_LINKS: RECOMMENDED_SENTINEL_CAMERA_ENTRY_LINKS,
        CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: (
            RECOMMENDED_SENTINEL_RULE_ENTITY_EXCLUSIONS
        ),
        CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W: (
            RECOMMENDED_SENTINEL_APPLIANCE_POWER_THRESHOLD_W
        ),
        CONF_SENTINEL_APPLIANCE_DURATION_MIN: (
            RECOMMENDED_SENTINEL_APPLIANCE_DURATION_MIN
        ),
        CONF_SENTINEL_AWAY_PLUGS: list(RECOMMENDED_SENTINEL_AWAY_PLUGS),
        CONF_SENTINEL_AWAY_PLUG_DELAY_MIN: RECOMMENDED_SENTINEL_AWAY_PLUG_DELAY_MIN,
        CONF_SENTINEL_NETWORK_ENABLED: RECOMMENDED_SENTINEL_NETWORK_ENABLED,
        CONF_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN: (
            RECOMMENDED_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN
        ),
        CONF_SENTINEL_NETWORK_UNKNOWN_DEVICE_GRACE_MIN: (
            RECOMMENDED_SENTINEL_NETWORK_UNKNOWN_DEVICE_GRACE_MIN
        ),
        CONF_SENTINEL_NETWORK_GUEST_IDLE_DAYS: (
            RECOMMENDED_SENTINEL_NETWORK_GUEST_IDLE_DAYS
        ),
        CONF_SENTINEL_NETWORK_AUDIT_SHARE_DETAILS: (
            RECOMMENDED_SENTINEL_NETWORK_AUDIT_SHARE_DETAILS
        ),
        CONF_SENTINEL_HA_TOKEN_STALE_DAYS: RECOMMENDED_SENTINEL_HA_TOKEN_STALE_DAYS,
        CONF_SENTINEL_AUTH_IP_RETENTION_DAYS: (
            RECOMMENDED_SENTINEL_AUTH_IP_RETENTION_DAYS
        ),
        CONF_SENTINEL_DAILY_DIGEST_ENABLED: RECOMMENDED_SENTINEL_DAILY_DIGEST_ENABLED,
        CONF_SENTINEL_DAILY_DIGEST_TIME: RECOMMENDED_SENTINEL_DAILY_DIGEST_TIME,
        CONF_SENTINEL_PERSISTENT_RECORD: RECOMMENDED_SENTINEL_PERSISTENT_RECORD,
        CONF_SENTINEL_OUTDOOR_TEMPERATURE_ENTITY: (
            RECOMMENDED_SENTINEL_OUTDOOR_TEMPERATURE_ENTITY
        ),
        # None = quiet hours disabled (the engine treats absent start/end as off).
        CONF_SENTINEL_QUIET_HOURS_START: None,
        CONF_SENTINEL_QUIET_HOURS_END: None,
        CONF_SENTINEL_QUIET_HOURS_SEVERITIES: list(
            RECOMMENDED_SENTINEL_QUIET_HOURS_SEVERITIES
        ),
        # See const.py: optional LLM response-language override for the
        # finding explainer only (explain/llm_explain.LLMExplainer).
        # Discovery and triage text is machine-parsed and never translated.
        CONF_SENTINEL_RESPONSE_LANGUAGE: RECOMMENDED_SENTINEL_RESPONSE_LANGUAGE,
    }

    # The autonomy level and override duration (#783) keep a value an older
    # install stored in the entry options when the subentry has none, rather
    # than reset it: a level of 0 there silences Sentinel.
    autonomy_defaults: dict[str, Any] = {
        CONF_SENTINEL_AUTONOMY_LEVEL: RECOMMENDED_SENTINEL_AUTONOMY_LEVEL,
        CONF_SENTINEL_RUNTIME_OVERRIDE_TTL_MINUTES: (
            RECOMMENDED_SENTINEL_RUNTIME_OVERRIDE_TTL_MINUTES
        ),
    }

    # Automatic actions run only as a dry run so far (#789): nothing turns
    # live execution on, and the dry run and its settings are read from the
    # Sentinel subentry alone, so a value an older build or a hand edit left
    # in the entry options changes nothing.
    options[CONF_SENTINEL_AUTO_EXECUTION_ENABLED] = False
    stored = dict(sentinel_subentry.data) if sentinel_subentry is not None else {}
    # Read as the form stores them: a hand edit cannot widen what is allowed.
    options[CONF_SENTINEL_AUTO_EXEC_CANARY_MODE] = dry_run(
        stored.get(CONF_SENTINEL_AUTO_EXEC_CANARY_MODE)
    )
    options[CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES] = allowed_action_services(
        stored.get(CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES)
    )
    options[CONF_SENTINEL_AUTO_EXECUTE_MAX_ACTIONS_PER_HOUR] = actions_per_hour(
        stored.get(CONF_SENTINEL_AUTO_EXECUTE_MAX_ACTIONS_PER_HOUR)
    )

    if sentinel_subentry is None:
        for key, value in {**sentinel_defaults, **autonomy_defaults}.items():
            options.setdefault(key, value)
        # No subentry → Sentinel is not configured; force disabled so that tasks
        # are not restarted after the subentry is deleted and the entry reloads.
        options[CONF_SENTINEL_ENABLED] = False
        return

    data = dict(sentinel_subentry.data)
    for key, value in sentinel_defaults.items():
        options[key] = data.get(key, value)
    for key, value in autonomy_defaults.items():
        options[key] = data.get(key, options.get(key, value))

    for key in (
        CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH,
        CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT,
    ):
        if data.get(key):
            options[key] = data[key]
        else:
            options.pop(key, None)

    # Sentinel notify service takes precedence when set; otherwise keep global value.
    sentinel_notify = str(data.get(CONF_NOTIFY_SERVICE, "") or "").strip()
    if sentinel_notify:
        options[CONF_NOTIFY_SERVICE] = sentinel_notify


def _provider_capabilities_from_settings(settings: Mapping[str, Any]) -> set[str]:
    """Derive capability categories from settings keys."""
    caps: set[str] = set()
    for cat in ("chat", "vlm", "summarization", "embedding"):
        if settings.get(f"{cat}_model") or settings.get(cat):
            caps.add(cat)
    return caps or {"chat"}


def _model_provider_from_subentry(subentry: ConfigSubentry) -> ModelProviderConfig:
    """Convert a stored model provider subentry into a dataclass."""
    data = dict(subentry.data)
    settings = data.get("settings", {})
    if not isinstance(settings, Mapping):
        settings = {}
    provider_type: ProviderType = data.get("provider_type", "ollama")
    name = data.get("name") or subentry.title or provider_type
    caps = _coerce_capabilities(data.get("capabilities"))
    if not caps:
        caps = _provider_capabilities_from_settings(settings)
    return ModelProviderConfig(
        entry_id=subentry.subentry_id,
        name=name,
        provider_type=provider_type,
        capabilities=with_implied_capabilities(caps),
        data={"settings": dict(settings), "name": name},
        deployment=_deployment_for(provider_type, data),
    )


def get_model_provider_subentries(
    _hass: Any, config_entry: ConfigEntry
) -> dict[str, ModelProviderConfig]:
    """Return all configured model provider subentries."""
    providers: dict[str, ModelProviderConfig] = {}
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TYPE_MODEL_PROVIDER:
            continue
        provider = _model_provider_from_subentry(subentry)
        providers[provider.entry_id] = provider
    return providers


def _legacy_provider_id(entry: ConfigEntry, provider: str) -> str:
    """Generate a stable pseudo-ID for legacy providers."""
    return f"{entry.entry_id}_{provider}_legacy"


def _legacy_ollama_urls(options: Mapping[str, Any]) -> dict[str, str]:
    """Return resolved legacy Ollama URLs by category."""
    base_url = str(options.get(CONF_OLLAMA_URL) or RECOMMENDED_OLLAMA_URL)
    return {
        "base": base_url,
        "chat": str(options.get(CONF_OLLAMA_CHAT_URL) or base_url),
        "vlm": str(
            options.get(CONF_OLLAMA_VLM_URL, RECOMMENDED_OLLAMA_VLM_URL) or base_url
        ),
        "summarization": str(options.get(CONF_OLLAMA_SUMMARIZATION_URL) or base_url),
    }


def _ollama_legacy_provider_settings(
    options: Mapping[str, Any],
    name: str,
    base_url: str,
    categories: set[str],
) -> dict[str, Any]:
    """
    Build settings for a legacy Ollama provider.

    A model name never saved stays None: setup then picks the default from what
    the server has (#1107).
    """
    settings: dict[str, Any] = {
        "name": name,
        "provider_type": "ollama",
        "base_url": base_url,
    }

    if "chat" in categories:
        settings.update(
            {
                "chat_url": base_url,
                "chat_model": options.get(CONF_OLLAMA_CHAT_MODEL),
                "chat_keepalive": options.get(
                    CONF_OLLAMA_CHAT_KEEPALIVE, RECOMMENDED_OLLAMA_CHAT_KEEPALIVE
                ),
                "chat_context": options.get(
                    CONF_OLLAMA_CHAT_CONTEXT_SIZE, RECOMMENDED_OLLAMA_CONTEXT_SIZE
                ),
                "reasoning": options.get(CONF_OLLAMA_REASONING),
            }
        )

    if "vlm" in categories:
        settings.update(
            {
                "vlm_url": base_url,
                "vlm_model": options.get(CONF_OLLAMA_VLM),
                "vlm_keepalive": options.get(
                    CONF_OLLAMA_VLM_KEEPALIVE, RECOMMENDED_OLLAMA_VLM_KEEPALIVE
                ),
                "vlm_context": options.get(
                    CONF_OLLAMA_VLM_CONTEXT_SIZE, RECOMMENDED_OLLAMA_CONTEXT_SIZE
                ),
            }
        )

    if "summarization" in categories:
        settings.update(
            {
                "summarization_url": base_url,
                "summarization_model": options.get(CONF_OLLAMA_SUMMARIZATION_MODEL),
                "summarization_keepalive": options.get(
                    CONF_OLLAMA_SUMMARIZATION_KEEPALIVE,
                    RECOMMENDED_OLLAMA_SUMMARIZATION_KEEPALIVE,
                ),
                "summarization_context": options.get(
                    CONF_OLLAMA_SUMMARIZATION_CONTEXT_SIZE,
                    RECOMMENDED_OLLAMA_CONTEXT_SIZE,
                ),
            }
        )

    if "embedding" in categories:
        settings["embedding_model"] = options.get(
            CONF_OLLAMA_EMBEDDING_MODEL, RECOMMENDED_OLLAMA_EMBEDDING_MODEL
        )

    return settings


def _build_ollama_legacy_providers(
    entry: ConfigEntry, options: Mapping[str, Any]
) -> dict[str, ModelProviderConfig]:
    """Create legacy Ollama provider configs from options."""
    urls = _legacy_ollama_urls(options)
    category_urls = {
        "chat": urls["chat"],
        "vlm": urls["vlm"],
        "summarization": urls["summarization"],
        "embedding": urls["chat"],
    }

    url_groups: dict[str, set[str]] = {}
    for category, url in category_urls.items():
        url_groups.setdefault(url, set()).add(category)

    providers: dict[str, ModelProviderConfig] = {}
    multi_provider = len(url_groups) > 1
    label_map = {
        "chat": "Chat",
        "vlm": "VLM",
        "summarization": "Summarization",
        "embedding": "Embedding",
    }
    for url, categories in url_groups.items():
        label_categories = sorted(
            cat for cat in categories if cat != "embedding"
        ) or sorted(categories)
        label = ", ".join(label_map.get(cat, cat.title()) for cat in label_categories)
        name = "Primary Ollama" if not multi_provider else f"Ollama ({label})"
        settings = _ollama_legacy_provider_settings(options, name, url, categories)
        provider_id = _legacy_provider_id(
            entry, f"ollama_{'_'.join(sorted(categories))}"
        )
        providers[provider_id] = ModelProviderConfig(
            entry_id=provider_id,
            name=settings["name"],
            provider_type="ollama",
            capabilities=with_implied_capabilities(categories),
            data={"settings": settings},
            deployment=_DEPLOYMENT_DEFAULTS.get("ollama", "edge"),
        )

    return providers


def _build_openai_legacy_provider(
    entry: ConfigEntry, options: Mapping[str, Any]
) -> ModelProviderConfig | None:
    """Create a legacy OpenAI provider if configured."""
    api_key = options.get(CONF_API_KEY)
    if not api_key:
        return None
    settings = {
        "name": "Cloud LLM - OpenAI",
        "provider_type": "openai",
        "api_key": api_key,
        "chat_model": options.get(
            CONF_OPENAI_CHAT_MODEL, RECOMMENDED_OPENAI_CHAT_MODEL
        ),
        "vlm_model": options.get(CONF_OPENAI_VLM, RECOMMENDED_OPENAI_VLM),
        "summarization_model": options.get(
            CONF_OPENAI_SUMMARIZATION_MODEL, RECOMMENDED_OPENAI_SUMMARIZATION_MODEL
        ),
        "embedding_model": options.get(
            CONF_OPENAI_EMBEDDING_MODEL, RECOMMENDED_OPENAI_EMBEDDING_MODEL
        ),
    }
    return ModelProviderConfig(
        entry_id=_legacy_provider_id(entry, "openai"),
        name=settings["name"],
        provider_type="openai",
        capabilities=with_implied_capabilities(
            {"chat", "vlm", "summarization", "embedding"}
        ),
        data={"settings": settings},
        deployment=_DEPLOYMENT_DEFAULTS.get("openai", "cloud"),
    )


def _build_gemini_legacy_provider(
    entry: ConfigEntry, options: Mapping[str, Any]
) -> ModelProviderConfig | None:
    """Create a legacy Gemini provider if configured."""
    api_key = options.get(CONF_GEMINI_API_KEY)
    if not api_key:
        return None
    settings = {
        "name": "Cloud LLM - Gemini",
        "provider_type": "gemini",
        "api_key": api_key,
        "chat_model": options.get(
            CONF_GEMINI_CHAT_MODEL, RECOMMENDED_GEMINI_CHAT_MODEL
        ),
        "vlm_model": options.get(CONF_GEMINI_VLM, RECOMMENDED_GEMINI_VLM),
        "summarization_model": options.get(
            CONF_GEMINI_SUMMARIZATION_MODEL, RECOMMENDED_GEMINI_SUMMARIZATION_MODEL
        ),
        "embedding_model": options.get(
            CONF_GEMINI_EMBEDDING_MODEL, RECOMMENDED_GEMINI_EMBEDDING_MODEL
        ),
    }
    return ModelProviderConfig(
        entry_id=_legacy_provider_id(entry, "gemini"),
        name=settings["name"],
        provider_type="gemini",
        capabilities=with_implied_capabilities(
            {"chat", "vlm", "summarization", "embedding"}
        ),
        data={"settings": settings},
        deployment=_DEPLOYMENT_DEFAULTS.get("gemini", "cloud"),
    )


def legacy_model_provider_configs(
    entry: ConfigEntry, options: Mapping[str, Any]
) -> dict[str, ModelProviderConfig]:
    """Build pseudo provider configs from legacy options."""
    providers: dict[str, ModelProviderConfig] = {}
    providers.update(_build_ollama_legacy_providers(entry, options))
    for builder in (_build_openai_legacy_provider, _build_gemini_legacy_provider):
        provider = builder(entry, options)
        if provider:
            providers[provider.entry_id] = provider
    return providers


def resolve_model_provider_configs(
    entry: ConfigEntry, options: Mapping[str, Any]
) -> dict[str, ModelProviderConfig]:
    """
    Return the entry's Model Provider subentries; none means no provider.

    The pre-subentry options are turned into subentries once, by the v2 -> v3
    migration, and every entry that reaches setup has been through it. An
    entry with no Model Provider is therefore a new one, or one whose last
    provider was deleted, and it has nothing to run on. Building the legacy
    "Primary Ollama" here made such an entry probe and use a server at the
    default URL that nobody had configured (#1118).
    """
    _ = options  # the legacy options are read by the migration only
    return get_model_provider_subentries(None, entry)


def _feature_from_subentry(subentry: ConfigSubentry) -> FeatureConfig:
    """Convert a stored feature subentry to a dataclass."""
    data = dict(subentry.data)
    fallback_ids = data.get(CONF_FEATURE_FALLBACK_PROVIDER_IDS)
    if fallback_ids and isinstance(fallback_ids, list):
        fallback_provider_ids = [str(fid) for fid in fallback_ids]
    else:
        fallback_provider_ids = None

    return FeatureConfig(
        entry_id=subentry.subentry_id,
        name=data.get("name") or subentry.title,
        feature_type=data.get("feature_type", ""),
        model_provider_id=data.get("model_provider_id"),
        model=dict(data.get(CONF_FEATURE_MODEL, {})),
        config=dict(data.get("config", {})),
        fallback_provider_ids=fallback_provider_ids,
        provider_deployment=(
            stored
            if (stored := data.get(CONF_FEATURE_PROVIDER_DEPLOYMENT))
            in ("edge", "cloud")
            else None
        ),
    )


def get_feature_subentries(
    _hass: Any, config_entry: ConfigEntry
) -> dict[str, FeatureConfig]:
    """Return explicit feature subentries."""
    features: dict[str, FeatureConfig] = {}
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TYPE_FEATURE:
            continue
        feature = _feature_from_subentry(subentry)
        features[feature.entry_id] = feature
    return features


def legacy_feature_configs(
    entry: ConfigEntry,
    providers: Mapping[str, ModelProviderConfig],
    options: Mapping[str, Any],
) -> dict[str, FeatureConfig]:
    """Infer feature configs from legacy options."""
    providers_by_type: dict[str, list[ModelProviderConfig]] = {}
    providers_by_type_category: dict[str, dict[str, ModelProviderConfig]] = {}
    for provider in providers.values():
        providers_by_type.setdefault(provider.provider_type, []).append(provider)
        for capability in provider.capabilities:
            providers_by_type_category.setdefault(provider.provider_type, {})[
                capability
            ] = provider

    def _legacy_model_data(
        category: str | None, provider_type: str, opts: Mapping[str, Any]
    ) -> dict[str, Any]:
        if not category:
            return {}
        spec = MODEL_CATEGORY_SPECS.get(category, {})
        model_key = _model_key_for(category, provider_type)
        model_name = (
            opts.get(model_key)
            if model_key
            else spec.get("recommended_models", {}).get(provider_type)
        )
        model_data: dict[str, Any] = {}
        if model_name:
            model_data[CONF_FEATURE_MODEL_NAME] = model_name
        temp_key = spec.get("temperature_key")
        if temp_key and opts.get(temp_key) is not None:
            model_data[CONF_FEATURE_MODEL_TEMPERATURE] = opts.get(temp_key)

        if provider_type == "ollama":
            keepalive_map = {
                "chat": CONF_OLLAMA_CHAT_KEEPALIVE,
                "vlm": CONF_OLLAMA_VLM_KEEPALIVE,
                "summarization": CONF_OLLAMA_SUMMARIZATION_KEEPALIVE,
            }
            context_map = {
                "chat": CONF_OLLAMA_CHAT_CONTEXT_SIZE,
                "vlm": CONF_OLLAMA_VLM_CONTEXT_SIZE,
                "summarization": CONF_OLLAMA_SUMMARIZATION_CONTEXT_SIZE,
            }
            keepalive_key = keepalive_map.get(category)
            if keepalive_key and opts.get(keepalive_key) is not None:
                model_data[CONF_FEATURE_MODEL_KEEPALIVE] = opts.get(keepalive_key)
            context_key = context_map.get(category)
            if context_key and opts.get(context_key) is not None:
                model_data[CONF_FEATURE_MODEL_CONTEXT_SIZE] = opts.get(context_key)
            if category == "chat" and opts.get(CONF_OLLAMA_REASONING) is not None:
                model_data[CONF_FEATURE_MODEL_REASONING] = opts.get(
                    CONF_OLLAMA_REASONING
                )

        return model_data

    def _feature(
        feature_type: str, provider_type_opt: str, default_provider: str
    ) -> FeatureConfig | None:
        provider_type = str(options.get(provider_type_opt, default_provider))
        category = FEATURE_CATEGORY_MAP.get(feature_type)
        provider = providers_by_type_category.get(provider_type, {}).get(category or "")
        if not provider:
            provider_list = providers_by_type.get(provider_type, [])
            provider = provider_list[0] if provider_list else None
        if not provider:
            return None
        model_data = _legacy_model_data(category, provider.provider_type, options)
        return FeatureConfig(
            entry_id=f"{entry.entry_id}_{feature_type}_legacy",
            name=feature_type.replace("_", " ").title(),
            feature_type=feature_type,
            model_provider_id=provider.entry_id,
            model=model_data,
            config={},
        )

    features: dict[str, FeatureConfig] = {}
    mapping = [
        ("conversation", CONF_CHAT_MODEL_PROVIDER, "ollama"),
        ("camera_image_analysis", CONF_VLM_PROVIDER, "ollama"),
        ("conversation_summary", CONF_SUMMARIZATION_MODEL_PROVIDER, "ollama"),
    ]
    for feat_type, opt_key, default in mapping:
        feature = _feature(feat_type, opt_key, default)
        if feature:
            features[feature.entry_id] = feature
    return features


def resolve_feature_configs(
    entry: ConfigEntry,
    providers: Mapping[str, ModelProviderConfig],
    options: Mapping[str, Any],
) -> dict[str, FeatureConfig]:
    """Return explicit feature configs or inferred legacy defaults."""
    features = get_feature_subentries(None, entry)
    if features:
        return features
    return legacy_feature_configs(entry, providers, options)


def _apply_openai_compatible_to_category(
    options: dict[str, Any], category: str, settings: Mapping[str, Any]
) -> None:
    """Overlay OpenAI-compatible provider settings for a model category."""
    if category == "embedding":
        # Embedding-specific keys so a dedicated embedding server does not
        # clobber the chat provider's base URL (and vice versa).
        if base_url := settings.get("base_url"):
            options[CONF_OPENAI_COMPATIBLE_EMBEDDING_URL] = base_url
        options[CONF_OPENAI_COMPATIBLE_EMBEDDING_API_KEY] = settings.get(
            "api_key", "none"
        )
        if (dims := settings.get(CONF_OPENAI_COMPATIBLE_EMBEDDING_DIMS)) is not None:
            options[CONF_OPENAI_COMPATIBLE_EMBEDDING_DIMS] = dims
    else:
        if base_url := settings.get("base_url"):
            options[CONF_OPENAI_COMPATIBLE_BASE_URL] = base_url
        options[CONF_OPENAI_COMPATIBLE_API_KEY] = settings.get("api_key", "none")


def _apply_provider_to_category(
    options: dict[str, Any], category: str, provider: ModelProviderConfig
) -> None:
    """Overlay provider settings for a model category onto options."""
    settings = provider.data.get("settings", {})
    spec = MODEL_CATEGORY_SPECS.get(category, {})
    provider_key = spec.get("provider_key")
    if provider_key:
        options[provider_key] = provider.provider_type

    if provider.provider_type == "ollama":
        base_url = settings.get("base_url", RECOMMENDED_OLLAMA_URL)
        options.setdefault(CONF_OLLAMA_URL, base_url)
        if category == "chat":
            options[CONF_OLLAMA_CHAT_URL] = base_url
        if category == "vlm":
            options[CONF_OLLAMA_VLM_URL] = base_url
        if category == "summarization":
            options[CONF_OLLAMA_SUMMARIZATION_URL] = base_url
        if category == "embedding":
            options[CONF_OLLAMA_EMBEDDING_URL] = base_url
        if category == "sentinel":
            options[CONF_OLLAMA_SENTINEL_URL] = base_url

    if provider.provider_type == "openai" and (api_key := settings.get("api_key")):
        options[CONF_API_KEY] = api_key

    if provider.provider_type == "openai_compatible":
        _apply_openai_compatible_to_category(options, category, settings)

    if provider.provider_type == "gemini" and (api_key := settings.get("api_key")):
        options[CONF_GEMINI_API_KEY] = api_key

    if provider.provider_type == "anthropic" and (api_key := settings.get("api_key")):
        options[CONF_ANTHROPIC_API_KEY] = api_key

    if category == "embedding":
        options[CONF_EMBEDDING_MODEL_PROVIDER] = provider.provider_type


def _apply_feature_model_to_options(
    options: dict[str, Any],
    category: str,
    provider_type: str,
    model_data: Mapping[str, Any],
) -> None:
    spec = MODEL_CATEGORY_SPECS.get(category, {})
    model_key = _model_key_for(category, provider_type)
    model_name = model_data.get(CONF_FEATURE_MODEL_NAME) or spec.get(
        "recommended_models", {}
    ).get(provider_type)
    if model_key and model_name:
        options[model_key] = model_name

    temp_key = spec.get("temperature_key")
    temp_value = model_data.get(CONF_FEATURE_MODEL_TEMPERATURE)
    if temp_value is None:
        temp_value = spec.get("recommended_temperature")
    if temp_key and temp_value is not None:
        options[temp_key] = temp_value

    top_p_key = spec.get("top_p_key")
    top_p_value = model_data.get(CONF_FEATURE_MODEL_TOP_P)
    if top_p_key and top_p_value is not None:
        options[top_p_key] = top_p_value

    if provider_type == "ollama":
        keepalive_map = {
            "chat": CONF_OLLAMA_CHAT_KEEPALIVE,
            "vlm": CONF_OLLAMA_VLM_KEEPALIVE,
            "summarization": CONF_OLLAMA_SUMMARIZATION_KEEPALIVE,
            "sentinel": CONF_OLLAMA_SENTINEL_KEEPALIVE,
            "embedding": CONF_OLLAMA_EMBEDDING_KEEPALIVE,
        }
        context_map = {
            "chat": CONF_OLLAMA_CHAT_CONTEXT_SIZE,
            "vlm": CONF_OLLAMA_VLM_CONTEXT_SIZE,
            "summarization": CONF_OLLAMA_SUMMARIZATION_CONTEXT_SIZE,
            "sentinel": CONF_OLLAMA_SENTINEL_CONTEXT_SIZE,
        }
        keepalive_key = keepalive_map.get(category)
        keepalive_val = model_data.get(CONF_FEATURE_MODEL_KEEPALIVE)
        if keepalive_key and keepalive_val is not None:
            options[keepalive_key] = keepalive_val
        context_key = context_map.get(category)
        context_val = model_data.get(CONF_FEATURE_MODEL_CONTEXT_SIZE)
        if context_key and context_val is not None:
            options[context_key] = context_val
        if (
            category == "chat"
            and model_data.get(CONF_FEATURE_MODEL_REASONING) is not None
        ):
            options[CONF_OLLAMA_REASONING] = model_data.get(
                CONF_FEATURE_MODEL_REASONING
            )

    if category == "chat":
        reasoning_val = model_data.get(CONF_FEATURE_MODEL_REASONING)
        if reasoning_val is not None:
            options[CONF_CHAT_REASONING] = reasoning_val
        budget_val = model_data.get(CONF_FEATURE_MODEL_REASONING_BUDGET)
        if isinstance(budget_val, (int, float)) and budget_val > 0:
            options[CONF_CHAT_REASONING_BUDGET] = int(budget_val)
        by_model = model_data.get(CONF_FEATURE_MODEL_REASONING_BY_MODEL)
        if isinstance(by_model, Mapping) and by_model:
            options[CONF_CHAT_REASONING_BY_MODEL] = dict(by_model)


MODEL_CATEGORIES = ("chat", "vlm", "summarization", "embedding", "sentinel")

# Categories with no automatic provider: left unresolved, their consumer
# falls back on its own. Sentinel without a "Sentinel Model" feature runs on
# the chat model (#866); an automatic pick would move it to whichever
# provider happens to be first.
OPT_IN_CATEGORIES: frozenset[str] = frozenset({"sentinel"})


def _warn_unserved_opt_in(
    features: Mapping[str, FeatureConfig],
    category_provider: Mapping[str, ModelProviderConfig],
    providers_by_id: Mapping[str, ModelProviderConfig],
) -> None:
    """
    Log an opt-in feature that names no provider (none chosen, or deleted).

    Not one held local: it does not run on the Conversation model, and setup
    says so in a line of its own (#1216).
    """
    held = features_held_local(features, providers_by_id)
    for feature in features.values():
        cat = FEATURE_CATEGORY_MAP.get(feature.feature_type)
        if (
            cat in OPT_IN_CATEGORIES
            and cat not in category_provider
            and cat not in held
            and not providers_by_id.get(feature.model_provider_id or "")
        ):
            LOGGER.warning(
                "Feature '%s' has no model provider (none chosen, or the "
                "chosen one was deleted); %s runs on the Conversation model. "
                "Choose a provider for the feature to use one of its own.",
                feature.feature_type,
                cat,
            )


def _warn_moved_features(
    demoted: list[tuple[FeatureConfig, str, ModelProviderConfig]],
    dangling: list[tuple[FeatureConfig, str]],
    category_provider: Mapping[str, ModelProviderConfig],
    kept_local: Mapping[str, FeatureConfig],
) -> None:
    """Log each feature that does not run on the provider it is assigned."""
    for feature, cat, pinned in demoted:
        replacement = category_provider.get(cat)
        LOGGER.warning(
            "Feature '%s' is assigned model provider '%s' (%s), which has "
            "no %s support; %s. Reassign the feature to a provider that "
            "supports %s to silence this.",
            feature.feature_type,
            pinned.name,
            pinned.provider_type,
            cat,
            f"using '{replacement.name}' instead"
            if replacement
            else "it runs on the Conversation model instead"
            if cat in OPT_IN_CATEGORIES
            else "no configured provider can serve it either",
            cat,
        )
    # Deleting a provider reloads at once (#1115), and the feature moves to
    # the first provider that can serve it: say where it went. A feature whose
    # deleted provider was local moves only to another local one (#1216);
    # with none, it runs nothing, and setup says so in Repairs. An opt-in
    # category with no ranked fallback left is not filled from other
    # providers, and _warn_unserved_opt_in already says it runs on the
    # Conversation model.
    for feature, cat in dangling:
        replacement = category_provider.get(cat)
        if cat in OPT_IN_CATEGORIES and replacement is None:
            continue
        if replacement is None and cat in kept_local:
            LOGGER.warning(
                "Feature '%s' is assigned a local model provider that no "
                "longer exists, and no other local provider can serve %s. It "
                "is not moved to a cloud provider on its own, so it does not "
                "run. Reconfigure the feature to choose its provider.",
                feature.feature_type,
                cat,
            )
            continue
        LOGGER.warning(
            "Feature '%s' is assigned a model provider that no longer exists; "
            "%s. Reconfigure the feature to choose its provider.",
            feature.feature_type,
            f"using '{replacement.name}' ({replacement.provider_type}, "
            f"{replacement.deployment}) instead"
            if replacement
            else "no configured provider can serve it",
        )


def _warn_deleted_fallbacks(
    features: Mapping[str, FeatureConfig],
    providers_by_id: Mapping[str, ModelProviderConfig],
) -> None:
    """
    Log each feature whose ranked fallbacks name a deleted provider (#1118).

    _feature_chain skips such an id, so the feature has fewer fallbacks than
    its form shows, or none, and nothing else says so: the deleted-provider
    warning above covers only the provider the feature is assigned.
    """
    # With no provider at all the no-provider notice says what to do, and the
    # feature form cannot drop the ids until one exists.
    if not providers_by_id:
        return
    for feature in features.values():
        if not FEATURE_CATEGORY_MAP.get(feature.feature_type):
            continue
        ranked = dict.fromkeys(feature.fallback_provider_ids or [])
        missing = [fb_id for fb_id in ranked if fb_id not in providers_by_id]
        if not missing:
            continue
        LOGGER.warning(
            "Feature '%s' ranks %d fallback model provider(s) that no longer "
            "exist; they are skipped. Open the feature and save it to choose "
            "its fallbacks again.",
            feature.feature_type,
            len(missing),
        )


def _kept_local(
    features: Mapping[str, FeatureConfig],
    providers_by_id: Mapping[str, ModelProviderConfig],
) -> dict[str, FeatureConfig]:
    """
    Return {category: feature} for features that must not move to the cloud.

    A feature whose assigned provider was deleted, was local when setup last
    saw it, and has no ranked fallback left to serve the category (#1216).
    Automatic selection would otherwise hand it to the first capable provider,
    and with only cloud ones left, conversation text, camera images or home
    state would go to a service the user never chose for the feature. A ranked
    fallback is the user's own choice, cloud or not, and is not touched here.

    A feature with no record of its provider's deployment (the provider was
    deleted before a version that records it ran) is not kept: nothing says
    it was local.
    """
    kept: dict[str, FeatureConfig] = {}
    for feature in features.values():
        cat = FEATURE_CATEGORY_MAP.get(feature.feature_type)
        if (
            cat
            and feature.model_provider_id
            and feature.model_provider_id not in providers_by_id
            and feature.provider_deployment == "edge"
            and not _feature_chain(feature, providers_by_id, cat)
        ):
            kept.setdefault(cat, feature)
    return kept


def _resolve_category_providers(
    features: Mapping[str, FeatureConfig],
    providers_by_id: Mapping[str, ModelProviderConfig],
    *,
    warn: bool = False,
) -> dict[str, ModelProviderConfig]:
    """
    Return {category: provider} - the single source of truth for who serves what.

    Every resolver goes through this. Splitting the decision is what let the
    three of them disagree: the embedding-piggybacks-on-chat rule lived only in
    resolve_runtime_options, so once a pin was dropped the runtime options and
    the fallback chain picked different providers, and setup then paired one
    provider's model instance with another's entry_id - the ranked provider
    never built, the other one built twice, and no fallback notification
    because the ids appeared to match.

    *warn* logs each feature that does not run on its assigned provider: a
    dropped pin (the provider cannot serve the category) or a deleted one. It
    also logs a feature whose ranked fallbacks name a deleted provider.
    Only the caller that runs on every reload sets it, so one reconfigure does
    not print the same line three times.
    """
    category_provider: dict[str, ModelProviderConfig] = {}
    demoted: list[tuple[FeatureConfig, str, ModelProviderConfig]] = []
    # Pinned to a provider that no longer exists (deleted, #1115).
    dangling: list[tuple[FeatureConfig, str]] = []

    for feature in features.values():
        cat = FEATURE_CATEGORY_MAP.get(feature.feature_type)
        if not cat:
            continue
        chain = _feature_chain(feature, providers_by_id, cat)
        if chain:
            category_provider.setdefault(cat, chain[0])
        pinned = providers_by_id.get(feature.model_provider_id or "")
        if pinned and (not chain or chain[0].entry_id != pinned.entry_id):
            demoted.append((feature, cat, pinned))
        elif feature.model_provider_id and not pinned:
            dangling.append((feature, cat))

    kept_local = _kept_local(features, providers_by_id)

    def _may_serve(provider: ModelProviderConfig, cat: str) -> bool:
        """Return whether automatic selection may give *cat* to *provider*."""
        return (
            cat in provider.capabilities
            and _provider_supports_category(provider, cat)
            # A feature whose local provider was deleted stays local (#1216).
            and not (cat in kept_local and provider.deployment == "cloud")
        )

    for cat in MODEL_CATEGORIES:
        if cat in category_provider or cat in OPT_IN_CATEGORIES:
            continue
        # Without an embedding feature of its own, embeddings ride along with
        # the chat provider when it can serve them (legacy behaviour).
        if (
            cat == "embedding"
            and "chat" in category_provider
            and _may_serve(category_provider["chat"], cat)
        ):
            category_provider[cat] = category_provider["chat"]
            continue
        for provider in providers_by_id.values():
            if _may_serve(provider, cat):
                category_provider[cat] = provider
                break

    if warn:
        _warn_unserved_opt_in(features, category_provider, providers_by_id)
        _warn_moved_features(demoted, dangling, category_provider, kept_local)
        _warn_deleted_fallbacks(features, providers_by_id)

    return category_provider


def build_model_deployments(
    entry: ConfigEntry,
    providers: Mapping[str, ModelProviderConfig],
    options: Mapping[str, Any],
) -> dict[str, str]:
    """
    Return {category: deployment} for all model categories.

    Uses the feature→provider mapping when subentries are present, then falls
    back to provider capabilities for any uncovered category.
    """
    features = resolve_feature_configs(entry, providers, options)
    category_provider = _resolve_category_providers(features, dict(providers))
    return {cat: p.deployment for cat, p in category_provider.items()}


# Model-name families of the cloud types, whose model names are their own.
# Ollama and OpenAI-compatible servers may serve any name, so they have none.
_CLOUD_MODEL_PREFIXES: dict[str, tuple[str, ...]] = {
    "openai": ("gpt-", "chatgpt-", "o1", "o3", "o4"),
    "gemini": ("gemini-", "models/gemini-"),
    "anthropic": ("claude-",),
}


@cache
def _offered_models(provider_type: str) -> frozenset[str]:
    """Return every model name offered for *provider_type*, lowercased."""
    offered: set[str] = set()
    for spec in MODEL_CATEGORY_SPECS.values():
        providers = spec.get("providers", {})
        if isinstance(providers, Mapping):
            offered.update(str(m).lower() for m in providers.get(provider_type) or [])
    return frozenset(offered)


def _is_ollama_style(name: str) -> bool:
    """
    Return True for a name that reads as an Ollama model.

    Ollama's model picker saves names with their tag ("qwen3.8:latest"), and
    the Ollama lists offer the rest ("gpt-oss"). A colon also marks an OpenAI
    fine-tune ("ft:..."), which is caught here on purpose: a fine-tune belongs
    to one account, and a dangling pin cannot say which (#1022).
    """
    return ":" in name or name in _offered_models("ollama")


def _model_name_fits(name: object, provider_type: str) -> bool:
    """
    Return True when *name* can be a model of *provider_type* (#1118).

    Used only for a pin whose provider was deleted, whose type is unknown:
    - a name offered for the type always fits;
    - a cloud type takes a name of its own family, never an Ollama-style one;
    - Ollama takes a tagged name, or any name no cloud type offers or names;
    - an OpenAI-compatible server (or another open type) takes any name but
      an Ollama-style one, so two proxies serving one custom name keep it.
    A missing or empty name fits nothing, and the recommended model is used.
    """
    if not isinstance(name, str) or not name.strip():
        return False
    lowered = name.strip().lower()
    if lowered in _offered_models(provider_type):
        return True
    own = _CLOUD_MODEL_PREFIXES.get(provider_type)
    if own is not None:
        return lowered.startswith(own) and not _is_ollama_style(lowered)
    if provider_type == "ollama":
        if ":" in lowered:
            return True
        cloud_prefixes = tuple(p for ps in _CLOUD_MODEL_PREFIXES.values() for p in ps)
        return not lowered.startswith(cloud_prefixes) and not any(
            lowered in _offered_models(other) for other in _CLOUD_MODEL_PREFIXES
        )
    return not _is_ollama_style(lowered)


def _model_for_resolved_provider(
    feature: FeatureConfig,
    provider: ModelProviderConfig,
    providers_by_id: Mapping[str, ModelProviderConfig],
) -> Mapping[str, object]:
    """
    Return the feature's model settings, less a model name meant for another provider.

    When a category resolves to a provider the feature is not pinned to, the
    stored model name was chosen for a different service and means nothing
    here - writing it onto the new provider's model key asks for a model that
    does not exist (a Gemini embedding name handed to OpenAI, which then 404s
    on every call while setup still reports healthy). Dropping it lets the
    recommended model for this provider type stand in. Temperature and the
    Ollama tuning keys are provider-agnostic and stay. When the pinned
    provider was deleted, the name is kept only if _model_name_fits says it
    can be a model of the provider the feature moved to.
    """
    pin = feature.model_provider_id
    if not pin or pin == provider.entry_id:
        return feature.model
    # A pin naming a provider that no longer exists does not say what type it
    # was, so the name is judged by itself (#1118): kept when it can be this
    # provider's model, so a user's custom name survives, and dropped when it
    # plainly belongs to another type (a Gemini name sent to OpenAI fails
    # every request).
    if pin not in providers_by_id and _model_name_fits(
        feature.model.get(CONF_FEATURE_MODEL_NAME), provider.provider_type
    ):
        return feature.model
    return {
        key: value
        for key, value in feature.model.items()
        if key != CONF_FEATURE_MODEL_NAME
    }


def resolved_feature_models(
    features: Mapping[str, FeatureConfig],
    providers: Mapping[str, ModelProviderConfig],
) -> list[tuple[FeatureConfig, str, ModelProviderConfig, object]]:
    """
    Return (feature, category, provider, model name) as the runtime pairs them.

    The same resolution resolve_runtime_options applies, so a check of what a
    feature runs (#1110) follows a dropped or dangling pin the way the model
    calls do. The model name is None when the recommended model stands in.
    """
    providers_by_id = dict(providers)
    paired: list[tuple[FeatureConfig, str, ModelProviderConfig, object]] = []
    for cat, provider in _resolve_category_providers(features, providers_by_id).items():
        for feature in features.values():
            if FEATURE_CATEGORY_MAP.get(feature.feature_type) != cat:
                continue
            model = _model_for_resolved_provider(feature, provider, providers_by_id)
            paired.append((feature, cat, provider, model.get(CONF_FEATURE_MODEL_NAME)))
    return paired


def unnamed_ollama_categories(entry: ConfigEntry) -> set[str]:
    """
    Return the categories that run an Ollama default for want of a saved name.

    A feature saved with no model name, one whose name was dropped because it
    moved to another provider, or a category with no feature at all (#1107).
    """
    options = _options_for(entry)
    providers = resolve_model_provider_configs(entry, options)
    features = resolve_feature_configs(entry, providers, options)
    unnamed = {
        cat
        for cat, provider in _resolve_category_providers(
            features, dict(providers)
        ).items()
        if provider.provider_type == "ollama"
    }
    featured: set[str] = set()
    for _feature, cat, _provider, model in resolved_feature_models(features, providers):
        featured.add(cat)
        if model:
            unnamed.discard(cat)
    return {
        cat
        for cat in unnamed
        if cat in featured or not options.get(_model_key_for(cat, "ollama") or "")
    }


def configured_sentinel_model(entry: ConfigEntry) -> str:
    """
    Return what identifies the model Sentinel is set to run on (#1173).

    The Sentinel Model feature's provider and model, else Conversation's. From
    the saved settings alone, so a provider being down does not change it.
    """
    options = _options_for(entry)
    providers = resolve_model_provider_configs(entry, options)
    features = resolve_feature_configs(entry, providers, options)
    configured = {
        cat: f"{provider.entry_id}|{model or ''}"
        for _feature, cat, provider, model in resolved_feature_models(
            features, providers
        )
    }
    return configured.get("sentinel") or configured.get("chat") or ""


def held_local_features(entry: ConfigEntry) -> dict[str, FeatureConfig]:
    """Return features_held_local for *entry*, from its saved settings alone."""
    options = _options_for(entry)
    providers = resolve_model_provider_configs(entry, options)
    features = resolve_feature_configs(entry, providers, options)
    return features_held_local(features, providers)


def resolve_runtime_options(entry: ConfigEntry) -> dict[str, Any]:
    """
    Return effective options merging subentries with legacy values.

    This keeps global flags intact while allowing model/feature selection to
    flow through subentries.
    """
    base_options = _options_for(entry)
    providers = resolve_model_provider_configs(entry, base_options)
    features = resolve_feature_configs(entry, providers, base_options)

    options = dict(base_options)
    sentinel_subentry = get_sentinel_subentry(None, entry)
    _apply_sentinel_options(options, sentinel_subentry)
    providers_by_id = dict(providers)

    category_provider = _resolve_category_providers(
        features, providers_by_id, warn=True
    )

    for cat, provider in category_provider.items():
        _apply_provider_to_category(options, cat, provider)
        for feature in features.values():
            if FEATURE_CATEGORY_MAP.get(feature.feature_type) != cat:
                continue
            _apply_feature_model_to_options(
                options,
                cat,
                provider.provider_type,
                _model_for_resolved_provider(feature, provider, providers_by_id),
            )

    return options


# Provider types whose providers each hold a key (and, for OpenAI-compatible,
# a server) of their own.
# Provider types whose client carries the provider's own credential, so two
# providers of one type with different keys or servers get a client each
# (#970). Ollama clients are keyed by server URL instead.
KEYED_PROVIDER_TYPES = frozenset({"openai", "gemini", "anthropic", "openai_compatible"})


def provider_credential(provider: ModelProviderConfig) -> tuple[str, ...] | None:
    """
    Return what a provider's client is built from, or None when it has none.

    The API key; for an OpenAI-compatible server, its base URL and key.
    """
    settings = provider.data.get("settings", {})
    if provider.provider_type == "openai_compatible":
        base_url = settings.get("base_url")
        if not base_url:
            return None
        return (str(base_url), str(settings.get("api_key") or "none"))
    if provider.provider_type in KEYED_PROVIDER_TYPES:
        api_key = settings.get("api_key")
        return (str(api_key),) if api_key else None
    return None


def _another_account_of(
    provider: ModelProviderConfig, head: ModelProviderConfig
) -> bool:
    """
    Return True when *provider* is another account or server of head's type.

    Such a provider runs on its own key or server (#970), so an automatic
    chain (a feature with no provider chosen) leaves it out: that type's
    requests stay on the head's account, never one set up for another feature.
    """
    if (
        provider.provider_type != head.provider_type
        or provider.provider_type not in KEYED_PROVIDER_TYPES
    ):
        return False
    # Compared as runtime builds clients, so a missing and an empty key on
    # one server are the same account.
    return provider_credential(provider) != provider_credential(head)


def resolve_fallback_chains(
    entry: ConfigEntry,
    providers: Mapping[str, ModelProviderConfig],
    options: Mapping[str, Any],
) -> dict[str, list[ModelProviderConfig]]:
    """
    Return {category: [primary, fallback1, ...]} for each model category.

    Uses explicit fallback_provider_ids from feature subentries when available,
    otherwise builds an automatic chain from remaining capable providers,
    leaving out another account or server of the head's type (#970).
    """
    features = resolve_feature_configs(entry, providers, options)
    return fallback_chains_for(features, providers)


def fallback_chains_for(
    features: Mapping[str, FeatureConfig],
    providers: Mapping[str, ModelProviderConfig],
) -> dict[str, list[ModelProviderConfig]]:
    """
    Return the chains resolve_fallback_chains builds, from resolved configs.

    For a caller that already holds features and providers, such as the
    retired-model check (#1113), which must see the fallbacks setup builds.
    """
    providers_by_id = dict(providers)
    category_provider = _resolve_category_providers(features, providers_by_id)
    kept_local = _kept_local(features, providers_by_id)

    chains: dict[str, list[ModelProviderConfig]] = {}

    for feature in features.values():
        cat = FEATURE_CATEGORY_MAP.get(feature.feature_type)
        if not cat:
            continue
        chain = _feature_chain(feature, providers_by_id, cat)
        # An opt-in category the other resolvers left unresolved runs on the
        # chat model, so a chain of its own would only be probed for nothing.
        if chain and (cat in category_provider or cat not in OPT_IN_CATEGORIES):
            chains[cat] = chain

    # Every chain must start at the provider the other resolvers settled on:
    # setup pairs the model instance built from the runtime options with
    # chains[cat][0]'s entry_id and deployment, so a different head files that
    # instance under a provider that did not build it.
    for cat in MODEL_CATEGORIES:
        head = category_provider.get(cat)
        if head is None:
            continue
        existing = chains.get(cat)
        if existing and existing[0].entry_id == head.entry_id:
            continue
        chain = [head]
        chain.extend(
            provider
            for provider in providers_by_id.values()
            if provider.entry_id != head.entry_id
            and cat in provider.capabilities
            and _provider_supports_category(provider, cat)
            and not _another_account_of(provider, head)
            # Moved to another local provider after its own was deleted: no
            # cloud provider behind it either (#1216).
            and not (cat in kept_local and provider.deployment == "cloud")
        )
        chains[cat] = chain

    return chains


def features_held_local(
    features: Mapping[str, FeatureConfig],
    providers: Mapping[str, ModelProviderConfig],
) -> dict[str, FeatureConfig]:
    """
    Return {category: feature} for features that run nothing to stay local.

    The feature's local provider was deleted and the only way left to run it
    is a cloud provider the user did not choose for it (#1216): a capable
    cloud provider for automatic selection, or, for the Sentinel Model, a
    Conversation model that is or can fall back to a cloud one. Setup builds
    no model for these and raises a Repairs issue naming them.

    A category nothing at all can serve is not listed: there is nowhere it
    could have moved to.
    """
    providers_by_id = dict(providers)
    category_provider = _resolve_category_providers(features, providers_by_id)
    kept_local = _kept_local(features, providers_by_id)
    held: dict[str, FeatureConfig] = {}
    for cat, feature in kept_local.items():
        if cat in category_provider or cat in OPT_IN_CATEGORIES:
            continue
        if any(
            provider.deployment == "cloud"
            and cat in provider.capabilities
            and _provider_supports_category(provider, cat)
            for provider in providers_by_id.values()
        ):
            held[cat] = feature
    # Sentinel is never filled by automatic selection: without a provider of
    # its own it runs on the Conversation model, and through that model's
    # fallbacks, which is the same move when any of them is a cloud one.
    sentinel = kept_local.get("sentinel")
    if sentinel is not None and "sentinel" not in category_provider:
        chat_chain = fallback_chains_for(features, providers).get("chat", [])
        if "chat" in held or any(p.deployment == "cloud" for p in chat_chain):
            held["sentinel"] = sentinel
    return held


def split_embedding_chain(
    chain: list[ModelProviderConfig],
) -> tuple[list[ModelProviderConfig], list[ModelProviderConfig]]:
    """
    Split an embedding chain into the providers kept and those left out (#751).

    The store holds vectors of one model, and every provider of a type embeds
    with the one model configured for that type, so only fallbacks of the
    primary's type embed with its model. Any other fallback would mix models
    in the store: wrong search results when the sizes match, every write
    failing when they differ.

    Of those, only another Ollama server behind an Ollama primary is kept
    (#853): its build of the model is checked against the primary's (#855).
    A second OpenAI or Gemini account embeds on its own key (#970), but its
    embeddings are not checked against the primary's the way an Ollama
    server's build is, and two OpenAI-compatible servers can serve other
    weights under one model name with no way to tell; both stay left out.
    """
    if not chain:
        return [], []
    head = chain[0]

    def _kept(provider: ModelProviderConfig) -> bool:
        return head.provider_type == "ollama" and provider.provider_type == "ollama"

    kept = [head, *(p for p in chain[1:] if _kept(p))]
    left_out = [p for p in chain[1:] if not _kept(p)]
    return kept, left_out


def chosen_fallback_ids(
    entry: ConfigEntry,
    providers: Mapping[str, ModelProviderConfig],
    options: Mapping[str, Any],
    category: str,
) -> set[str]:
    """Return the fallback providers the user picked for a category's feature."""
    return {
        provider_id
        for feature in resolve_feature_configs(entry, providers, options).values()
        if FEATURE_CATEGORY_MAP.get(feature.feature_type) == category
        for provider_id in feature.fallback_provider_ids or []
    }
