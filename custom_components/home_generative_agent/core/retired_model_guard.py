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
Fallbacks need no check of their own: an OpenAI fallback behind an OpenAI
primary runs the primary's model, and behind another provider type it runs
the current default, since the v6 migration trimmed every provider's settings
to its URL and key.

One issue per shutdown date and phase. Home Assistant keeps an issue's
dismissal when it is updated and across restarts, so a single issue would let
an Ignore on one model's notice hide the next: the early warning hiding the
error on the shutdown day, or an old shutdown's error hiding a newer one. The
warning ids and the error ids are distinct, and each carries its date. A timer
re-checks at the next shutdown date, so a running instance moves a model from
its warning to its error without a restart. A reload keeps the issues, with
their dismissal; only a disable or a removal clears them.
"""

from __future__ import annotations

import datetime as dt
import inspect
import re
from collections import defaultdict
from typing import TYPE_CHECKING, Any, NamedTuple

from homeassistant.core import callback
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.event import async_track_point_in_time
from homeassistant.util import dt as dt_util

from ..const import DOMAIN, FEATURE_NAMES  # noqa: TID252
from .subentry_resolver import resolved_feature_models

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

    from .subentry_types import FeatureConfig, ModelProviderConfig

# Translation keys; the ids add the shutdown date and the entry id.
ISSUE_RETIRED_OPENAI_MODEL = "retired_openai_model"
ISSUE_RETIRED_OPENAI_MODEL_SHUT_DOWN = "retired_openai_model_shut_down"


class Retirement(NamedTuple):
    """When OpenAI shuts a model down and what HGA offers in its place."""

    shutdown: dt.date
    replacement: str


# From OpenAI's deprecations page (read 2026-11-29). Replacements are OpenAI's
# own mapping where HGA offers that model, else the closest one HGA offers.
RETIRED_OPENAI_MODELS: dict[str, Retirement] = {
    "o4-mini": Retirement(dt.date(2026, 10, 23), "gpt-6.1-terra"),
    "gpt-4.1-nano": Retirement(dt.date(2026, 10, 23), "gpt-6-luna"),
    "gpt-5": Retirement(dt.date(2026, 12, 11), "gpt-6.1-sol"),
    "gpt-5-mini": Retirement(dt.date(2026, 12, 11), "gpt-6.1-terra"),
    "gpt-5-nano": Retirement(dt.date(2026, 12, 11), "gpt-6-luna"),
}

# Home Assistant 2026.11 links an issue to its config entry and hides it while
# the entry is disabled, which also covers a disable during a setup retry,
# when the integration's unload never runs. 2026.8 (the minimum) lacks it.
_ISSUE_TAKES_ENTRY = (
    "config_entry_id" in inspect.signature(ir.async_create_issue).parameters
)

# A dated snapshot ("gpt-5-2025-08-07") retires with its alias.
_SNAPSHOT_SUFFIX = re.compile(r"-\d{4}-\d{2}-\d{2}$")


class RetiredUse(NamedTuple):
    """One feature that runs a retired model."""

    feature: str
    model: str
    retirement: Retirement


def retirement_for(model: object) -> Retirement | None:
    """Return the retirement for an OpenAI model id, or None if it is current."""
    if not isinstance(model, str):
        return None
    name = model.strip().lower()
    return RETIRED_OPENAI_MODELS.get(name) or RETIRED_OPENAI_MODELS.get(
        _SNAPSHOT_SUFFIX.sub("", name)
    )


def retired_model_uses(
    features: Mapping[str, FeatureConfig],
    providers: Mapping[str, ModelProviderConfig],
) -> list[RetiredUse]:
    """Return each feature that runs a retired OpenAI model."""
    uses: list[RetiredUse] = []
    for feature, _cat, provider, model in resolved_feature_models(features, providers):
        if provider.provider_type != "openai":
            continue
        retirement = retirement_for(model)
        if retirement is not None:
            label = FEATURE_NAMES.get(feature.feature_type) or feature.name
            uses.append(RetiredUse(label, str(model), retirement))
    return uses


def issue_id(key: str, shutdown: dt.date, entry_id: str) -> str:
    """Return the id of one phase's issue for one shutdown date and entry."""
    return f"{key}_{shutdown:%Y%m%d}_{entry_id}"


def _all_issue_ids(entry_id: str) -> Iterator[str]:
    """Every id this entry can hold: two phases for each shutdown date."""
    for shutdown in {r.shutdown for r in RETIRED_OPENAI_MODELS.values()}:
        for key in (ISSUE_RETIRED_OPENAI_MODEL, ISSUE_RETIRED_OPENAI_MODEL_SHUT_DOWN):
            yield issue_id(key, shutdown, entry_id)


def _line(use: RetiredUse) -> str:
    """One language-neutral line: the translated text explains the columns."""
    return (
        f"- **{use.feature}**: `{use.model}` → `{use.retirement.replacement}` "
        f"({use.retirement.shutdown.isoformat()})"
    )


@callback
def async_sync_retired_model_issue(
    hass: HomeAssistant,
    entry_id: str,
    features: Mapping[str, FeatureConfig],
    providers: Mapping[str, ModelProviderConfig],
) -> dt.date | None:
    """Raise or clear each date's issue; return the next shutdown date still ahead."""
    by_date: dict[dt.date, list[RetiredUse]] = defaultdict(list)
    for use in retired_model_uses(features, providers):
        by_date[use.retirement.shutdown].append(use)
    today = dt_util.now().date()
    link: dict[str, Any] = {"config_entry_id": entry_id} if _ISSUE_TAKES_ENTRY else {}
    wanted: set[str] = set()
    for shutdown, uses in by_date.items():
        shut_down = shutdown <= today
        key = (
            ISSUE_RETIRED_OPENAI_MODEL_SHUT_DOWN
            if shut_down
            else ISSUE_RETIRED_OPENAI_MODEL
        )
        this_id = issue_id(key, shutdown, entry_id)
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
    for stale_id in _all_issue_ids(entry_id):
        if stale_id not in wanted:
            ir.async_delete_issue(hass, DOMAIN, stale_id)
    return min((d for d in by_date if d > today), default=None)


@callback
def async_setup_retired_model_issue(
    hass: HomeAssistant,
    entry: ConfigEntry,
    features: Mapping[str, FeatureConfig],
    providers: Mapping[str, ModelProviderConfig],
) -> None:
    """Sync the issues now and again at each shutdown date while loaded."""
    cancel: Callable[[], None] | None = None

    @callback
    def _resync(_now: dt.datetime | None = None) -> None:
        nonlocal cancel
        next_shutdown = async_sync_retired_model_issue(
            hass, entry.entry_id, features, providers
        )
        cancel = None
        if next_shutdown is not None:
            cancel = async_track_point_in_time(
                hass, _resync, dt_util.start_of_local_day(next_shutdown)
            )

    @callback
    def _cancel() -> None:
        if cancel is not None:
            cancel()

    _resync()
    entry.async_on_unload(_cancel)


@callback
def async_clear_retired_model_issue(hass: HomeAssistant, entry_id: str) -> None:
    """Drop every issue on disable and removal; a reload keeps their dismissal."""
    for stale_id in _all_issue_ids(entry_id):
        ir.async_delete_issue(hass, DOMAIN, stale_id)
