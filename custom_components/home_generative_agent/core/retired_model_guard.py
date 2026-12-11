"""
Raise repair issues when a feature runs an OpenAI model OpenAI has retired.

Setup saves the default model into each feature, so changing a default in
``const.py`` does not move an existing install (#1110): most OpenAI setups
made before #1108 still hold ``gpt-5`` or ``gpt-5-nano``, which OpenAI shuts
down on 2026-12-11. Their requests then fail with an error the user can only
explain by reading the release notes. These issues name each feature still on
such a model and the model to pick instead. They change nothing on their own:
the saved model may be a deliberate choice, and the data cannot tell.

What is checked is what runs: a feature's provider and model come from the
same resolution the model calls use (``resolved_feature_models``), so a pin to
a deleted provider that falls through to another OpenAI account is caught.
An OpenAI fallback needs no check of its own: behind an OpenAI primary it
runs the primary's model, and behind another provider type it runs the
current default, since the v6 migration trimmed every provider's settings to
its URL and key. A compatible fallback is another matter (below).

One issue per shutdown date, phase and set of lines. Home Assistant keeps an
issue's dismissal when it is updated and across restarts, so a single issue
would let an Ignore on one model's notice hide the next: the early warning
hiding the error on the shutdown day, an old shutdown's error hiding a newer
one, or an ignored warning hiding a feature moved later onto another model
retiring the same day (#1113). The warning ids and the error ids are distinct,
and each carries its date and a short digest of the lines it lists. Any change
to those lines makes a new issue, so one ignored and then partly fixed comes
back with the lines still left; that is the price of never hiding an addition,
as an issue's text does not survive a restart to compare against. Stale ids
are found in the issue registry, not derived from the tables, so an id of an
earlier digest, or of a date a later release drops, is still deleted. A timer
re-checks at the next shutdown date, so a running instance moves a model from
its warning to its error without a restart. A reload keeps the issues, with
their dismissal; only a disable or a removal clears them.

Text-to-speech providers are checked the same way, under their own issues:
OpenAI shuts down every model its speech endpoint serves on 2027-01-06, and
its replacement runs only on the Realtime API. From that date the TTS platform
speaks a retired saved model with the replacement (tts.py), so a TTS issue is
a warning before and after the date, with no error phase: it asks for the
switch to be made in the provider, and never claims speech has stopped.
Speech-to-text providers are handled the same way: OpenAI's transcription
models end on 2027-02-26, and the STT platform moves to gpt-transcribe itself.
Home Assistant reloads nothing when a subentry is deleted, so features, model
providers and TTS and STT providers are read again from the entry on every sync, and
a change to the entry that moves any reported line syncs at once: a deleted
OpenAI account or speech provider must not keep its warning, or turn into a false
"failing" error on the shutdown day.

OpenAI is reached in more ways than its own provider type (#1113). A
fine-tune ("ft:gpt-5-nano:org::id") shuts down with its base model, as OpenAI's
deprecations page says. An OpenAI-compatible provider, or a TTS or STT provider of
type Local, whose URL is OpenAI's own API is OpenAI too. A compatible model
provider there gets issues of its own: it calls Chat Completions only, so the
GPT-6 replacements need a provider of type OpenAI, and its fallbacks are
checked as well, since a compatible fallback runs its own default (gpt-4o, a
retiring model), never the primary's. A compatible provider at any other
address may be a proxy that forwards to OpenAI (LiteLLM, OpenRouter), a server
that serves its own model under an OpenAI name, or Azure with its own dates: a
retired OpenAI name there (with or without an "openai/" prefix) gets a hedged
warning that says so and never the error, which would claim requests fail that
may not. The compatible default itself is left out of that warning: setup
saves it into every feature, and local servers ignore the name.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import urlsplit

from homeassistant.config_entries import (
    SIGNAL_CONFIG_ENTRY_CHANGED,
    ConfigEntryChange,
)
from homeassistant.core import callback
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.event import async_track_point_in_time
from homeassistant.util import dt as dt_util

from ..const import (  # noqa: TID252
    CONF_STT_MODEL_NAME,
    CONF_TTS_MODEL_NAME,
    DOMAIN,
    FEATURE_CATEGORY_MAP,
    FEATURE_NAMES,
    MODEL_CATEGORY_SPECS,
    OPENAI_REALTIME_TTS_MODEL,
    RECOMMENDED_OPENAI_STT_MODEL,
    RECOMMENDED_OPENAI_TTS_MODEL,
    SUBENTRY_TYPE_STT_PROVIDER,
    SUBENTRY_TYPE_TTS_PROVIDER,
)
from .openai_endpoint import load_model_settings
from .subentry_resolver import (
    fallback_chains_for,
    resolve_feature_configs,
    resolve_model_provider_configs,
    resolved_feature_models,
    split_embedding_chain,
)
from .utils import ensure_http_url

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

    from .subentry_types import FeatureConfig, ModelProviderConfig

LOGGER = logging.getLogger(__name__)

# A fault while the shutdown-date timer re-checks spends that timer; try again
# after this long rather than never moving the warning to its error.
_RETRY_AFTER_FAULT = dt.timedelta(hours=1)

# Translation keys; the ids add the shutdown date and the entry id.
ISSUE_RETIRED_OPENAI_MODEL = "retired_openai_model"
ISSUE_RETIRED_OPENAI_MODEL_SHUT_DOWN = "retired_openai_model_shut_down"
ISSUE_RETIRED_OPENAI_TTS_MODEL = "retired_openai_tts_model"
# Raised by 3.46.1 and earlier on the shutdown date; no longer raised, still
# recognized so a stale one is deleted.
ISSUE_RETIRED_OPENAI_TTS_MODEL_SHUT_DOWN = "retired_openai_tts_model_shut_down"
ISSUE_RETIRED_OPENAI_STT_MODEL = "retired_openai_stt_model"
# A compatible provider at OpenAI's API: the fix is a provider of type OpenAI.
ISSUE_RETIRED_OPENAI_COMPATIBLE_MODEL = "retired_openai_compatible_model"
ISSUE_RETIRED_OPENAI_COMPATIBLE_MODEL_SHUT_DOWN = (
    "retired_openai_compatible_model_shut_down"
)
# A compatible server that may forward to OpenAI: a warning, with no error key.
ISSUE_RETIRED_OPENAI_MODEL_PROXY = "retired_openai_model_proxy"


class Retirement(NamedTuple):
    """When OpenAI shuts a model down and what HGA offers in its place."""

    shutdown: dt.date
    replacement: str | None


# From OpenAI's deprecations page (read 2026-11-29) and the shutdown_date
# /v1/models reports (2026-11-30). Replacements are OpenAI's own mapping where
# HGA offers that model, else the closest one HGA offers.
RETIRED_OPENAI_MODELS: dict[str, Retirement] = {
    "o4-mini": Retirement(dt.date(2026, 10, 23), "gpt-6.1-terra"),
    "gpt-4.1-nano": Retirement(dt.date(2026, 10, 23), "gpt-6-luna"),
    "gpt-5": Retirement(dt.date(2026, 12, 11), "gpt-6.1-sol"),
    "gpt-5-mini": Retirement(dt.date(2026, 12, 11), "gpt-6.1-terra"),
    "gpt-5-nano": Retirement(dt.date(2026, 12, 11), "gpt-6-luna"),
    "gpt-4o": Retirement(dt.date(2027, 1, 14), "gpt-6-luna"),
    "gpt-4o-mini": Retirement(dt.date(2027, 1, 14), "gpt-6-luna"),
    "gpt-4.1": Retirement(dt.date(2027, 1, 14), "gpt-6-luna"),
    "gpt-4.1-mini": Retirement(dt.date(2027, 1, 14), "gpt-6-luna"),
}

# Every model /v1/audio/speech serves. OpenAI names gpt-realtime-2.1-mini as
# the replacement; it answers 404 on that endpoint (checked 2026-11-30), so the
# TTS platform reaches it on the Realtime API (core/realtime_tts.py).
RETIRED_OPENAI_TTS_MODELS: dict[str, Retirement] = {
    "gpt-4o-mini-tts": Retirement(dt.date(2027, 1, 6), OPENAI_REALTIME_TTS_MODEL),
    "tts-1": Retirement(dt.date(2027, 1, 6), OPENAI_REALTIME_TTS_MODEL),
    "tts-1-hd": Retirement(dt.date(2027, 1, 6), OPENAI_REALTIME_TTS_MODEL),
}

# Every other model /v1/audio/transcriptions serves (deprecations page read
# 2026-12-11). gpt-transcribe answers on the same endpoint with the same
# request, so the STT platform only swaps the name (stt.py).
_STT_SHUTDOWN = dt.date(2027, 2, 26)
RETIRED_OPENAI_STT_MODELS: dict[str, Retirement] = {
    "gpt-4o-mini-transcribe": Retirement(_STT_SHUTDOWN, RECOMMENDED_OPENAI_STT_MODEL),
    # This snapshot ends before its alias does.
    "gpt-4o-mini-transcribe-2025-03-20": Retirement(
        dt.date(2027, 1, 20), RECOMMENDED_OPENAI_STT_MODEL
    ),
    "gpt-4o-transcribe": Retirement(_STT_SHUTDOWN, RECOMMENDED_OPENAI_STT_MODEL),
    "gpt-4o-transcribe-diarize": Retirement(
        _STT_SHUTDOWN, RECOMMENDED_OPENAI_STT_MODEL
    ),
    "whisper-1": Retirement(_STT_SHUTDOWN, RECOMMENDED_OPENAI_STT_MODEL),
}

# Per kind of issue: the models it covers and its (warning, error) keys, in the
# order _uses_per_kind returns each kind's uses. A kind with no error key keeps
# its warning after the shutdown date.
_KINDS: tuple[tuple[Mapping[str, Retirement], str, str | None], ...] = (
    (
        RETIRED_OPENAI_MODELS,
        ISSUE_RETIRED_OPENAI_MODEL,
        ISSUE_RETIRED_OPENAI_MODEL_SHUT_DOWN,
    ),
    # No error: speech goes on with the replacement after the date.
    (RETIRED_OPENAI_TTS_MODELS, ISSUE_RETIRED_OPENAI_TTS_MODEL, None),
    (RETIRED_OPENAI_STT_MODELS, ISSUE_RETIRED_OPENAI_STT_MODEL, None),
    (
        RETIRED_OPENAI_MODELS,
        ISSUE_RETIRED_OPENAI_COMPATIBLE_MODEL,
        ISSUE_RETIRED_OPENAI_COMPATIBLE_MODEL_SHUT_DOWN,
    ),
    (RETIRED_OPENAI_MODELS, ISSUE_RETIRED_OPENAI_MODEL_PROXY, None),
)

# Home Assistant 2026.11 links an issue to its config entry and hides it while
# the entry is disabled, which also covers a disable during a setup retry,
# when the integration's unload never runs. 2026.8 (the minimum) lacks it.
_ISSUE_TAKES_ENTRY = (
    "config_entry_id" in inspect.signature(ir.async_create_issue).parameters
)

# A dated snapshot ("gpt-5-2025-08-07") retires with its alias.
_SNAPSHOT_SUFFIX = re.compile(r"-\d{4}-\d{2}-\d{2}$")

# A fine-tune names its base model second: "ft:gpt-4o-mini-2024-07-18:org::id".
_FINE_TUNE_PREFIX = "ft:"

# How a proxy such as OpenRouter or LiteLLM may prefix OpenAI's model names.
_PROXY_PREFIX = "openai/"


def is_openai_api_url(url: object) -> bool:
    """Return True for a URL on OpenAI's own API (api.openai.com, eu.api...)."""
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        host = urlsplit(ensure_http_url(url.strip())).hostname
    except ValueError:
        return False
    if host is None:
        return False
    host = host.rstrip(".")  # "api.openai.com." is the same host
    return host == "api.openai.com" or host.endswith(".api.openai.com")


class RetiredUse(NamedTuple):
    """One feature that runs a retired model."""

    feature: str
    model: str
    retirement: Retirement


def retirement_for(
    model: object, table: Mapping[str, Retirement] = RETIRED_OPENAI_MODELS
) -> Retirement | None:
    """Return the retirement for an OpenAI model id, or None if it is current."""
    if not isinstance(model, str):
        return None
    name = model.strip().lower()
    if name.startswith(_FINE_TUNE_PREFIX):
        name = name.split(":", 2)[1]
    return table.get(name) or table.get(_SNAPSHOT_SUFFIX.sub("", name))


def _settings_url(data: Mapping[str, Any]) -> object:
    """Return the base URL a model, TTS or STT provider's settings store."""
    settings = data.get("settings")
    return settings.get("base_url") if isinstance(settings, Mapping) else None


# Where a provider sends its requests, as far as the guard can tell.
_OPENAI = "openai"
_COMPATIBLE_AT_OPENAI = "compatible_at_openai"
_PROXY = "proxy"


def _route(provider: ModelProviderConfig) -> str | None:
    """Return how the provider reaches OpenAI, or None if it does not."""
    if provider.provider_type == "openai":
        return _OPENAI
    if provider.provider_type != "openai_compatible":
        return None
    url = _settings_url(provider.data)
    if not isinstance(url, str) or not url.strip():
        return None  # setup builds no client without a URL, so nothing runs
    if is_openai_api_url(url):
        return _COMPATIBLE_AT_OPENAI
    return _PROXY


def _recommended(category: str, provider_type: str) -> object:
    """Return the model setup runs for a category when no name is saved."""
    spec = MODEL_CATEGORY_SPECS.get(category, {})
    return spec.get("recommended_models", {}).get(provider_type)


class _Run(NamedTuple):
    """One feature's model on one provider, as setup runs it."""

    route: str
    category: str
    label: str
    provider: ModelProviderConfig
    model: str
    fallback: bool


# The feature each category serves, to name a category with no feature subentry.
_CATEGORY_FEATURE = {cat: feature for feature, cat in FEATURE_CATEGORY_MAP.items()}


def _runs(
    features: Mapping[str, FeatureConfig],
    providers: Mapping[str, ModelProviderConfig],
) -> list[_Run]:
    """
    Every model a feature runs on a provider that may reach OpenAI.

    A missing name is the recommended model setup sends in its place. A
    compatible fallback runs its own stored model or that default, never the
    primary's (setup's _with_primary_settings), so it is listed too. An OpenAI
    fallback runs the primary's model, listed with the primary, or the current
    default, and needs no line. A category whose optional feature is off still
    runs on the provider setup picks for it (Conversation Summary's model is
    called anyway), so it is named after its feature. Embedding fallbacks are
    split as setup splits them: the others never run. Each provider counts
    once per feature and role, even when two share a name.
    """
    runs: dict[tuple[object, ...], _Run] = {}

    def _add(run: _Run) -> None:
        key = (run.route, run.category, run.label, run.provider.entry_id, run.fallback)
        runs.setdefault(key, run)

    labels: dict[str, list[str]] = defaultdict(list)
    for feature, cat, provider, model in resolved_feature_models(features, providers):
        label = FEATURE_NAMES.get(feature.feature_type) or feature.name
        labels[cat].append(label)
        route = _route(provider)
        name = model if isinstance(model, str) and model.strip() else None
        name = name or _recommended(cat, provider.provider_type)
        if route is not None and isinstance(name, str):
            _add(_Run(route, cat, label, provider, name, fallback=False))
    for cat, chain in fallback_chains_for(features, providers).items():
        members = split_embedding_chain(chain)[0] if cat == "embedding" else chain
        featureless = cat not in labels
        if featureless:
            feature_type = _CATEGORY_FEATURE.get(cat, cat)
            labels[cat].append(FEATURE_NAMES.get(feature_type) or feature_type)
        for index, provider in enumerate(members):
            if index == 0 and not featureless:
                continue  # the head is the feature's own provider, listed above
            route = _route(provider)
            if index > 0 and route not in (_COMPATIBLE_AT_OPENAI, _PROXY):
                continue
            if route is None:
                continue
            name = _stored_model(provider, cat) or _recommended(
                cat, provider.provider_type
            )
            if isinstance(name, str):
                for label in labels[cat]:
                    _add(_Run(route, cat, label, provider, name, fallback=index > 0))
    return list(runs.values())


def _stored_model(provider: ModelProviderConfig, category: str) -> object:
    """Return a model a provider's settings store for a category, if any."""
    settings = provider.data.get("settings")
    if not isinstance(settings, Mapping):
        return None
    stored = settings.get(f"{category}_model")
    return stored if isinstance(stored, str) and stored.strip() else None


def retired_model_uses(
    features: Mapping[str, FeatureConfig],
    providers: Mapping[str, ModelProviderConfig],
) -> list[RetiredUse]:
    """Return each feature that runs a retired model on a provider of type OpenAI."""
    return _uses(_runs(features, providers), _OPENAI)


def retired_compatible_uses(
    features: Mapping[str, FeatureConfig],
    providers: Mapping[str, ModelProviderConfig],
) -> list[RetiredUse]:
    """Return each retired model run by a compatible provider at OpenAI's API."""
    return _uses(_runs(features, providers), _COMPATIBLE_AT_OPENAI)


def retired_proxy_uses(
    features: Mapping[str, FeatureConfig],
    providers: Mapping[str, ModelProviderConfig],
) -> list[RetiredUse]:
    """Return each retired OpenAI name run by a compatible server elsewhere."""
    return _uses(_runs(features, providers), _PROXY)


def _uses(runs: Iterable[_Run], route: str) -> list[RetiredUse]:
    uses: list[RetiredUse] = []
    for run in runs:
        if run.route != route:
            continue
        name = run.model.strip()
        if route == _PROXY:
            default = _recommended(run.category, run.provider.provider_type)
            if isinstance(default, str) and name.lower() == default.lower():
                continue  # the compatible default: saved everywhere, often a stub
            if name.lower().startswith(_PROXY_PREFIX):
                name = name[len(_PROXY_PREFIX) :]
        retirement = retirement_for(name)
        if retirement is None:
            continue
        label = run.label
        if run.fallback:
            label = f"{label} ↪ {run.provider.name}"
        elif route != _OPENAI:
            label = f"{label} ({run.provider.name})"
        uses.append(RetiredUse(label, run.model, retirement))
    return uses


def saved_tts_models(entry: ConfigEntry) -> list[tuple[str, str]]:
    """
    Return (title, model) for each TTS provider that calls OpenAI itself.

    A Local provider pointed at OpenAI's API is OpenAI too. One elsewhere is
    not: local servers alias "tts-1" to their own voices (openedai-speech).
    """
    return _saved_audio_models(
        entry,
        SUBENTRY_TYPE_TTS_PROVIDER,
        CONF_TTS_MODEL_NAME,
        default_model=RECOMMENDED_OPENAI_TTS_MODEL,
        default_title="TTS",
    )


def saved_stt_models(entry: ConfigEntry) -> list[tuple[str, str]]:
    """
    Return (title, model) for each STT provider that calls OpenAI itself.

    Judged as for TTS: local servers alias "whisper-1" to their own model.
    """
    return _saved_audio_models(
        entry,
        SUBENTRY_TYPE_STT_PROVIDER,
        CONF_STT_MODEL_NAME,
        default_model=RECOMMENDED_OPENAI_STT_MODEL,
        default_title="STT",
    )


def _saved_audio_models(
    entry: ConfigEntry,
    subentry_type: str,
    model_key: str,
    *,
    default_model: str,
    default_title: str,
) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for subentry in entry.subentries.values():
        if subentry.subentry_type != subentry_type:
            continue
        # Same defaults the entities apply: no type means OpenAI.
        provider_type = subentry.data.get("provider_type") or "openai"
        if provider_type != "openai" and not (
            provider_type == "local" and is_openai_api_url(_settings_url(subentry.data))
        ):
            continue
        model = load_model_settings(subentry.data).get(model_key)
        if not isinstance(model, str) or not model:
            if provider_type != "openai":
                continue  # the Local default is not an OpenAI model
            model = default_model
        found.append((subentry.title or default_title, model))
    return found


def retired_tts_uses(tts_models: Iterable[tuple[str, str]]) -> list[RetiredUse]:
    """Return each TTS provider that runs a retired OpenAI speech model."""
    return _audio_uses(tts_models, RETIRED_OPENAI_TTS_MODELS)


def retired_stt_uses(stt_models: Iterable[tuple[str, str]]) -> list[RetiredUse]:
    """Return each STT provider that runs a retired OpenAI transcription model."""
    return _audio_uses(stt_models, RETIRED_OPENAI_STT_MODELS)


def _audio_uses(
    models: Iterable[tuple[str, str]], table: Mapping[str, Retirement]
) -> list[RetiredUse]:
    uses: list[RetiredUse] = []
    for title, model in models:
        retirement = retirement_for(model, table)
        if retirement is not None:
            uses.append(RetiredUse(title, model, retirement))
    return uses


class SavedInputs(NamedTuple):
    """What the issues are computed from, read from the entry's saved settings."""

    features: Mapping[str, FeatureConfig]
    providers: Mapping[str, ModelProviderConfig]
    tts_models: list[tuple[str, str]]
    stt_models: Sequence[tuple[str, str]] = ()


def saved_inputs(entry: ConfigEntry) -> SavedInputs:
    """Resolve features, providers and speech models as setup and runtime do."""
    options = {**entry.data, **entry.options}
    providers = resolve_model_provider_configs(entry, options)
    return SavedInputs(
        resolve_feature_configs(entry, providers, options),
        providers,
        saved_tts_models(entry),
        saved_stt_models(entry),
    )


def _reported(inputs: SavedInputs) -> Counter[tuple[str, RetiredUse]]:
    """
    Every line the issues would show, tagged with its kind's warning key.

    Counted, not a set: two TTS providers may share a title and a model, and
    deleting one of them must still change what is reported.
    """
    reported: Counter[tuple[str, RetiredUse]] = Counter()
    for (_table, warning_key, _error_key), uses in zip(
        _KINDS, _uses_per_kind(inputs), strict=True
    ):
        reported.update((warning_key, use) for use in uses)
    return reported


def _uses_per_kind(inputs: SavedInputs) -> list[list[RetiredUse]]:
    """Each kind's uses, in _KINDS order."""
    runs = _runs(inputs.features, inputs.providers)
    return [
        _uses(runs, _OPENAI),
        retired_tts_uses(inputs.tts_models),
        retired_stt_uses(inputs.stt_models),
        _uses(runs, _COMPATIBLE_AT_OPENAI),
        _uses(runs, _PROXY),
    ]


_DIGEST_LEN = 8

# The keys, a date, a digest of the listed lines and the entry id.
_ISSUE_ID = re.compile(
    "^(?P<key>"
    + "|".join(
        re.escape(key)
        for key in (
            *(key for _table, *keys in _KINDS for key in keys if key is not None),
            ISSUE_RETIRED_OPENAI_TTS_MODEL_SHUT_DOWN,
        )
    )
    + rf")_(?P<date>\d{{8}})(?:_[0-9a-f]{{{_DIGEST_LEN}}})?_(?P<entry>.+)$"
)


def issue_id(
    key: str, shutdown: dt.date, entry_id: str, uses: Iterable[RetiredUse]
) -> str:
    """Return the id of one phase's issue for one date, set of lines and entry."""
    lines = "\n".join(sorted(_line(use) for use in uses))
    digest = hashlib.sha256(lines.encode()).hexdigest()[:_DIGEST_LEN]
    return f"{key}_{shutdown:%Y%m%d}_{digest}_{entry_id}"


def parse_issue_id(an_id: str) -> tuple[str, str, str] | None:
    """
    Return (key, date, entry id) of one of these issues' ids, or None.

    The digest is optional: builds before #1113 made ids without it.
    """
    match = _ISSUE_ID.match(an_id)
    if match is None:
        return None
    return match["key"], match["date"], match["entry"]


def _entry_issue_ids(hass: HomeAssistant, entry_id: str) -> Iterator[str]:
    """Every id of these issues the registry holds for this entry."""
    for domain, an_id in list(ir.async_get(hass).issues):
        if domain != DOMAIN:
            continue
        parsed = parse_issue_id(an_id)
        if parsed is not None and parsed[2] == entry_id:
            yield an_id


def _line(use: RetiredUse) -> str:
    """One language-neutral line: the translated text explains the columns."""
    date = use.retirement.shutdown.isoformat()
    if use.retirement.replacement is None:
        return f"- **{use.feature}**: `{use.model}` ({date})"
    return (
        f"- **{use.feature}**: `{use.model}` → `{use.retirement.replacement}` ({date})"
    )


@callback
def async_sync_retired_model_issue(  # noqa: PLR0913
    hass: HomeAssistant,
    entry_id: str,
    features: Mapping[str, FeatureConfig],
    providers: Mapping[str, ModelProviderConfig],
    tts_models: Iterable[tuple[str, str]] = (),
    stt_models: Iterable[tuple[str, str]] = (),
) -> dt.date | None:
    """Raise or clear each date's issue; return the next shutdown date still ahead."""
    uses_per_kind = _uses_per_kind(
        SavedInputs(features, providers, list(tts_models), list(stt_models))
    )
    by_date: dict[tuple[str, str | None, dt.date], list[RetiredUse]] = defaultdict(list)
    for (_table, warning_key, error_key), uses in zip(
        _KINDS, uses_per_kind, strict=True
    ):
        for use in uses:
            by_date[(warning_key, error_key, use.retirement.shutdown)].append(use)
    today = dt_util.now().date()
    link: dict[str, Any] = {"config_entry_id": entry_id} if _ISSUE_TAKES_ENTRY else {}
    wanted: set[str] = set()
    for (warning_key, error_key, shutdown), uses in by_date.items():
        shut_down = error_key is not None and shutdown <= today
        key = error_key if shut_down and error_key is not None else warning_key
        this_id = issue_id(key, shutdown, entry_id, uses)
        wanted.add(this_id)
        ir.async_create_issue(
            hass,
            DOMAIN,
            this_id,
            is_fixable=False,
            severity=ir.IssueSeverity.ERROR if shut_down else ir.IssueSeverity.WARNING,
            translation_key=key,
            translation_placeholders={"features": "\n".join(_line(u) for u in uses)},
            **link,
        )
    for stale_id in list(_entry_issue_ids(hass, entry_id)):
        if stale_id not in wanted:
            ir.async_delete_issue(hass, DOMAIN, stale_id)
    # Only a date that moves a warning to its error needs the timer.
    return min(
        (d for _w, error_key, d in by_date if error_key is not None and d > today),
        default=None,
    )


@callback
def async_setup_retired_model_issue(
    hass: HomeAssistant,
    entry: ConfigEntry,
    read: Callable[[ConfigEntry], SavedInputs] | None = None,
) -> None:
    """Sync the issues now, at each shutdown date and on entry changes while loaded."""
    reader = saved_inputs if read is None else read
    cancel: Callable[[], None] | None = None
    synced: Counter[tuple[str, RetiredUse]] | None = None

    @callback
    def _resync(now: dt.datetime | None = None) -> None:
        nonlocal cancel, synced
        try:
            inputs = reader(entry)
            next_shutdown = async_sync_retired_model_issue(
                hass,
                entry.entry_id,
                inputs.features,
                inputs.providers,
                inputs.tts_models,
                inputs.stt_models,
            )
        except Exception:
            LOGGER.exception("Could not re-check features for retired OpenAI models")
            # The next change to the entry retries. A change-driven fault keeps
            # the armed timer; a timer-driven one has spent it, so arm a retry.
            synced = None
            if now is not None:
                cancel = async_track_point_in_time(
                    hass, _resync, now + _RETRY_AFTER_FAULT
                )
            return
        synced = _reported(inputs)
        if cancel is not None:
            cancel()
        cancel = None
        if next_shutdown is not None:
            cancel = async_track_point_in_time(
                hass, _resync, dt_util.start_of_local_day(next_shutdown)
            )

    @callback
    def _on_entry_changed(change: ConfigEntryChange, changed: ConfigEntry) -> None:
        # Also fires on every state transition; only a change that moves a
        # reported line (a deleted subentry, which reloads nothing) needs work.
        if changed.entry_id != entry.entry_id or change != ConfigEntryChange.UPDATED:
            return
        try:
            current = _reported(reader(entry))
        except Exception:  # noqa: BLE001 - _resync logs the same fault once
            current = None
        if current != synced:
            _resync()

    @callback
    def _cancel() -> None:
        if cancel is not None:
            cancel()

    _resync()
    entry.async_on_unload(_cancel)
    entry.async_on_unload(
        async_dispatcher_connect(hass, SIGNAL_CONFIG_ENTRY_CHANGED, _on_entry_changed)
    )


@callback
def async_clear_retired_model_issue(hass: HomeAssistant, entry_id: str) -> None:
    """Drop every issue on disable and removal; a reload keeps their dismissal."""
    for stale_id in list(_entry_issue_ids(hass, entry_id)):
        ir.async_delete_issue(hass, DOMAIN, stale_id)
