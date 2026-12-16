"""Shared types for configuration subentries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping

ProviderType = Literal[
    "ollama",
    "openai",
    "openai_compatible",
    "gemini",
    "anthropic",
    "triton",
    "docker_runner",
]


@dataclass
class ModelProviderConfig:
    """Subentry metadata for a model provider."""

    entry_id: str
    name: str
    provider_type: ProviderType
    capabilities: set[str]
    data: dict
    deployment: str = "edge"


@dataclass
class FeatureConfig:
    """Subentry metadata for a feature/tool."""

    entry_id: str
    name: str
    feature_type: str
    model_provider_id: str | None
    model: Mapping[str, object]
    config: Mapping[str, object]
    fallback_provider_ids: list[str] | None = None
    # Deployment ("edge" or "cloud") of the assigned provider when setup last
    # saw it; outlives the provider's deletion (#1216).
    provider_deployment: str | None = None
