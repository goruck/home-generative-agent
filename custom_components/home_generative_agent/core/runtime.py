"""HGA integration runtime data."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

    import httpx
    from homeassistant.config_entries import ConfigEntry
    from psycopg import AsyncConnection
    from psycopg.rows import DictRow
    from psycopg_pool import AsyncConnectionPool

    from custom_components.home_generative_agent.audit.store import AuditStore
    from custom_components.home_generative_agent.explain.llm_explain import LLMExplainer
    from custom_components.home_generative_agent.notify.actions import ActionHandler
    from custom_components.home_generative_agent.sentinel.auth_inventory import (
        AuthInventory,
    )
    from custom_components.home_generative_agent.sentinel.baseline import (
        SentinelBaselineUpdater,
    )
    from custom_components.home_generative_agent.sentinel.discovery_engine import (
        SentinelDiscoveryEngine,
    )
    from custom_components.home_generative_agent.sentinel.discovery_store import (
        DiscoveryStore,
    )
    from custom_components.home_generative_agent.sentinel.engine import SentinelEngine
    from custom_components.home_generative_agent.sentinel.network_inventory import (
        NetworkInventory,
    )
    from custom_components.home_generative_agent.sentinel.notifier import (
        SentinelNotifier,
    )
    from custom_components.home_generative_agent.sentinel.proposal_store import (
        ProposalStore,
    )
    from custom_components.home_generative_agent.sentinel.rule_registry import (
        RuleRegistry,
    )
    from custom_components.home_generative_agent.sentinel.suppression import (
        SuppressionManager,
    )

    from .embedding_record import EmbeddingFallbackGate, EmbeddingFingerprint
    from .provider_stall import ProviderStallTracker
    from .video_analyzer import VideoAnalyzer


def _set_event() -> asyncio.Event:
    event = asyncio.Event()
    event.set()
    return event


@dataclass
class HGAData:
    """HGA integration data."""

    options: dict[str, Any]
    chat_model: Any
    chat_model_options: dict[str, Any]
    vision_model: Any
    summarization_model: Any
    pool: AsyncConnectionPool[AsyncConnection[DictRow]] | None
    store: Any
    checkpointer: Any
    video_analyzer: VideoAnalyzer
    face_api_url: str
    face_recognition: bool
    person_gallery: Any
    pending_actions: dict[str, dict[str, Any]]
    suppression: SuppressionManager | None
    sentinel: SentinelEngine | None
    notifier: SentinelNotifier | None
    action_handler: ActionHandler | None
    audit_store: AuditStore | None
    explainer: LLMExplainer | None
    discovery_store: DiscoveryStore | None
    discovery_engine: SentinelDiscoveryEngine | None
    proposal_store: ProposalStore | None
    rule_registry: RuleRegistry | None
    baseline_updater: SentinelBaselineUpdater | None = None
    # False when no provider serves the Conversation feature: chat_model is
    # then a placeholder that answers nothing (#1216).
    chat_has_provider: bool = True
    # Network / HA-security audit: persistent, non-secret user+token inventory.
    auth_inventory: AuthInventory | None = None
    # Radio devices known to this home (Zigbee, Z-Wave, Bluetooth, Matter).
    network_inventory: NetworkInventory | None = None
    # Synchronous httpx client handed to the OpenAI provider instances. Held
    # here so async_unload_entry can close it: a fresh one is built on every
    # setup, so without an unload-time close a reload storm retains one client,
    # its connection pool, and its sockets per generation.
    openai_http_client: httpx.Client | None = None
    # Per-provider stall state shared by the model chains (#828).
    stall_tracker: ProviderStallTracker | None = None
    model_deployments: dict[str, str] = field(default_factory=dict)
    tool_content_hashes: dict[str, str] = field(default_factory=dict)
    # The house words each API's tools were indexed with (#848).
    tool_index_houses: dict[str, str] = field(default_factory=dict)
    tool_index_ready: bool = False
    tool_indexing_in_progress: bool = False
    tool_index_failed: bool = False
    # Set when a held embedding fallback is admitted while the index is being
    # written (#857): a failure of that write is the hold's, not a lasting
    # one, so it does not latch `tool_index_failed`.
    tool_index_rearmed: bool = False
    # Monotonic time before which no new tool-index pass starts, after one
    # timed out on the embedding provider (#969): each pass discovers every
    # API's tools and pages through the index first.
    tool_index_retry_after: float = 0.0
    # The background write of the tool index, when one is in flight. Held so
    # the unload can cancel and await it BEFORE the pool closes: a reload
    # (any options change) otherwise closes the pool under the write and the
    # task dies with PoolClosed, logged as a failed index.
    tool_index_task: asyncio.Task[None] | None = None
    # Conversation turns running now, and the event set while there are none:
    # a top-up no turn waits for writes only between turns (#1289).
    active_turns: int = 0
    turns_idle: asyncio.Event = field(default_factory=_set_event)
    # The memory store's embedding client (the fallback chain), the primary's
    # own client the re-embed uses, and the model the store should hold, for
    # the store's model record (#855); and the re-embed in flight, which the
    # unload cancels before the pool closes.
    embeddings: Any = None
    primary_embeddings: Any = None
    embedding_fingerprint: EmbeddingFingerprint | None = None
    # (server URL, model) for an Ollama primary, to read its build again.
    embedding_digest_source: tuple[str, str] | None = None
    # The Ollama embedding fallbacks setup left out for their build, and the
    # kept ones it could not fully check, read again in the background (#860).
    embedding_fallback_gate: EmbeddingFallbackGate | None = None
    reembed_task: asyncio.Task[None] | None = None
    # Builds of the primary the build watch saw served during the run in
    # flight, other than its target: its end check stops on them, even on
    # one pulled back since (#857).
    reembed_other_builds: list[str] | None = None
    # Adopted builds whose record check the database did not answer (#942).
    pending_build_notes: list[EmbeddingFingerprint] = field(default_factory=list)
    # Retries left for a failed tool index rebuild after an adopted build (#942).
    tool_index_rebuilds_left: int = 0
    # Fallback writer notes in flight, ended at unload before the pool (#857).
    embedding_note_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    # The vacuum after a finished re-embed (#857).
    vacuum_task: asyncio.Task[None] | None = None
    # Reads the Ollama builds again while the entry runs (#857).
    build_watch_task: asyncio.Task[None] | None = None
    # The caption camera backfill, cancelled at unload before the pool (#706).
    caption_backfill_task: asyncio.Task[None] | None = None
    # The hourly prune of old camera captions (#709), cancelled at unload
    # before the pool it deletes on is closed.
    caption_prune_task: asyncio.Task[None] | None = None

    @contextmanager
    def turn_active(self) -> Iterator[None]:
        """Mark a conversation turn as running (#1289)."""
        self.active_turns += 1
        self.turns_idle.clear()
        try:
            yield
        finally:
            self.active_turns -= 1
            if not self.active_turns:
                self.turns_idle.set()


type HGAConfigEntry = ConfigEntry[HGAData]
