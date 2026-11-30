"""
Raise a repair issue when a feature runs an OpenAI model OpenAI has retired.

Setup saves the default model into each feature, so changing a default in
``const.py`` does not move an existing install (#1110): most OpenAI setups
made before #1108 still hold ``gpt-5`` or ``gpt-5-nano``, which OpenAI shuts
down on 2026-12-11. Their requests then fail with an error the user can only
explain by reading the release notes. This issue names each feature still on
such a model and the model to pick instead. It changes nothing on its own:
the saved model may be a deliberate choice, and the data cannot tell.

Fallbacks need no check of their own. An OpenAI fallback behind an OpenAI
primary runs the primary's model, which the primary's line covers. Behind a
provider of another type it runs the current default (``_fallback_model_name``
in ``__init__.py``): a provider subentry stores no model, since the v6
migration trimmed every provider's settings to its URL and key.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import TYPE_CHECKING, NamedTuple

from homeassistant.core import callback
from homeassistant.helpers import issue_registry as ir
from homeassistant.util import dt as dt_util

from ..const import (  # noqa: TID252
    CONF_FEATURE_MODEL_NAME,
    DOMAIN,
    FEATURE_NAMES,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from homeassistant.core import HomeAssistant

    from .subentry_types import FeatureConfig, ModelProviderConfig

ISSUE_RETIRED_OPENAI_MODEL = "retired_openai_model"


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
    """Return each feature whose OpenAI primary runs a retired model."""
    uses: list[RetiredUse] = []
    for feature in features.values():
        primary = providers.get(feature.model_provider_id or "")
        if primary is None or primary.provider_type != "openai":
            continue
        model = feature.model.get(CONF_FEATURE_MODEL_NAME)
        retirement = retirement_for(model)
        if retirement is not None:
            label = FEATURE_NAMES.get(feature.feature_type) or feature.name
            uses.append(RetiredUse(label, str(model), retirement))
    return uses


def _issue_id(entry_id: str) -> str:
    """Per-entry issue id so two config entries cannot clobber each other."""
    return f"{ISSUE_RETIRED_OPENAI_MODEL}_{entry_id}"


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
) -> None:
    """Raise or clear the repair issue for features on a retired OpenAI model."""
    issue_id = _issue_id(entry_id)
    uses = retired_model_uses(features, providers)
    if not uses:
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return
    today = dt_util.now().date()
    shut_down = any(use.retirement.shutdown <= today for use in uses)
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=False,
        severity=ir.IssueSeverity.ERROR if shut_down else ir.IssueSeverity.WARNING,
        translation_key=ISSUE_RETIRED_OPENAI_MODEL,
        translation_placeholders={"features": "\n".join(_line(use) for use in uses)},
    )


@callback
def async_clear_retired_model_issue(hass: HomeAssistant, entry_id: str) -> None:
    """Drop the issue on unload and removal; the next setup re-checks it."""
    ir.async_delete_issue(hass, DOMAIN, _issue_id(entry_id))
