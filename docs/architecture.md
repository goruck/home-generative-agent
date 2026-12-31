# Architecture and Design

- [High-Level Overview](#high-level-overview)
- [LangGraph Agent](#langgraph-agent)
- [LLM Context Management](#llm-context-management)
- [Streaming](#streaming)
- [Latency](#latency)
- [Tools](#tools)
- [Hardware Reference Setup](#hardware-reference-setup)

---

## High-Level Overview

![Architecture diagram](../assets/hga_arch.png)

The integration follows [Home Assistant Core](https://developers.home-assistant.io/docs/development_index/) best practices and is compliant with [HACS](https://www.hacs.xyz/) publishing requirements.

The agent is built on [LangGraph](https://www.langchain.com/langgraph) and uses the HA `conversation` component for user interaction. It queries the Home Assistant LLM API to fetch home state and the native tools available to it, then extends that with custom LangChain tools for camera analysis, memory, automation creation, and more.

**Model tiers:** The architecture uses multiple specialized models rather than one large model for everything:

| Category | Provider | Default model | Purpose |
|---|---|---|---|
| Chat | OpenAI | gpt-6.1-terra | High-level reasoning and planning |
| Chat | Ollama | qwen3.8 | High-level reasoning and planning |
| Chat | Gemini | gemini-3.5-flash-lite | High-level reasoning and planning |
| Chat | Anthropic | claude-sonnet-4-6 | High-level reasoning and planning |
| Chat | OpenAI Compatible | gpt-4o | High-level reasoning and planning |
| VLM | Ollama | qwen3.5:9b | Image scene analysis |
| VLM | OpenAI | gpt-6-luna | Image scene analysis |
| VLM | Gemini | gemini-3.5-flash-lite | Image scene analysis |
| VLM | Anthropic | claude-sonnet-4-6 | Image scene analysis |
| VLM | OpenAI Compatible | gpt-4o | Image scene analysis |
| Summarization | Ollama | qwen3.5:9b | Primary model context summarization |
| Summarization | OpenAI | gpt-6-luna | Primary model context summarization |
| Summarization | Gemini | gemini-3.5-flash-lite | Primary model context summarization |
| Summarization | Anthropic | claude-haiku-4-5-20251001 | Primary model context summarization |
| Summarization | OpenAI Compatible | gpt-4o | Primary model context summarization |
| Sentinel | Ollama | qwen3.5:9b | Sentinel triage, discovery and explanations (optional; the chat model when off) |
| Sentinel | OpenAI | gpt-6-luna | Sentinel triage, discovery and explanations |
| Sentinel | Gemini | gemini-3.5-flash-lite | Sentinel triage, discovery and explanations |
| Sentinel | Anthropic | claude-haiku-4-5-20251001 | Sentinel triage, discovery and explanations |
| Sentinel | OpenAI Compatible | gpt-4o | Sentinel triage, discovery and explanations |
| Embeddings | Ollama | mxbai-embed-large | Semantic search |
| Embeddings | OpenAI | text-embedding-3-small | Semantic search |
| Embeddings | Gemini | gemini-embedding-001 | Semantic search |
| Embeddings | OpenAI Compatible | text-embedding-3-small | Semantic search |

Models can be cloud-based (best accuracy, higher cost) or edge-based (good accuracy, lowest cost). Edge models run under [Ollama](https://ollama.com/) or any OpenAI-compatible server (vLLM, llama.cpp, LiteLLM, etc.). Defaults are defined in `const.py` and configurable via the integration UI.

---

## LangGraph Agent

LangGraph powers the conversation agent as a stateful graph. The graph below models the agent workflow:

![Agent graph](../assets/graph.png)

The main workflow nodes each modify shared agent state. Solid edges are unconditional transitions; dashed edges are conditional.

| Node | Role |
|---|---|
| `__start__` | Graph entry point |
| `retrieve_tools` | Queries the vector index to select tools most relevant to the current message (see [Tool Retrieval](configuration.md#tool-retrieval-rag)); candidates that don't exist for the current turn are filtered out before binding (see [Tools](#tools)). `GetLiveContext` is always included (when it exists for the current turn) so the agent can verify entity state before acting or answer any conditional query regardless of phrasing. |
| `agent` | Runs the primary LLM with only the retrieved tools bound to its context |
| `action` | Executes tool calls; returns control to `agent`, except after a round in which every call was a critical-action confirmation refused because the user has not been asked for the PIN yet: the turn then ends, and the fixed PIN prompt is the reply (see [Critical Action PIN](configuration.md#critical-action-pin)). Multiple tool calls within a single turn execute concurrently via `asyncio.gather` with a 30 s per-tool timeout |
| `tool_loop_guard` | Intercepts if the agent requests more tool calls than the safety limit (3 rounds per turn) and gives each call it cuts off a "not run" result (so the history stays valid for the next model call). A turn made only of lookups (web search, live state, history), at least one of which succeeded, then gets one last model call with no tools, which answers from the results it has; no tool runs after the limit. Any other turn, or a last call that fails, is empty or asks for a tool again, gets a friendly message asking you to rephrase or break the request into smaller steps. Adds no message when the last round was a refused PIN confirmation and the fixed PIN line is the reply |
| `summarize_and_remove_messages` | When the agent does not call a tool, trims context if messages exceed the configured max and replaces trimmed messages with a shorter summary in the system message |
| `__end__` | Graph exit point |

The agent can call HA LLM API tools including [built-in intents](https://developers.home-assistant.io/docs/intent_builtin) like `HassTurnOn` and `HassTurnOff`. Lock intents are normalized to lock/unlock services; alarm intents are routed to the `alarm_control` tool. A `HassTurnOn`/`HassTurnOff` call that goes against a short command at the start of the request or the agent's offer (open or close, on or off, lock or unlock) is refused before it runs, and each of their results tells the model which command was sent to each entity (`action_performed`), so its reply matches ([#797](https://github.com/goruck/home-generative-agent/issues/797)).

---

## LLM Context Management

Context length is carefully managed to balance cost, accuracy, and latency and to avoid rate limits (e.g. OpenAI's Tokens per Minute restriction). The system trims messages that exceed a configured maximum and replaces them with a shorter summary inserted into the system message.

| Parameter | Default | Description |
|---|---|---|
| `max_messages_in_context` | `60` | Messages to keep in context before trimming |
| `max_tokens_in_context` | `32000` | Tokens to keep in context before trimming |
| `manage_context_with_tokens` | `true` | If `true`, use tokens; otherwise use message count |

These are configurable in the integration's **Options** flow.

**Prompt caching:** The system prompt is built as a stable prefix followed by a volatile tail. The prefix — your instructions, timezone, PIN/YAML guidance, the tool-error rule and the LLM APIs' exposed-entity context — is identical from turn to turn; the tail carries everything that changes per request: Home Assistant's date/time line, the memories retrieved for the request and the running conversation summary. Cloud providers cache by exact prefix (Anthropic in the order tools → system → messages, OpenAI and Gemini implicitly over the same prefix), so this ordering is what lets a later turn read the prefix back instead of paying to write it again. `core/prompt_cache.py` shapes the message per concrete model at call time: Anthropic receives the two parts as separate system blocks with an explicit `cache_control` breakpoint on the stable one (in addition to the client's automatic last-block breakpoint, which reuses conversation history inside a tool loop); every other provider receives the plain concatenated string. Retrieved tools are bound in name order and the memory search is keyed on the last user message for the whole turn, so neither changes the prefix between the model calls of one turn. Because the tool array heads the cached prefix, a turn that retrieves a different set of tools than the previous one still cannot read the previous cache entry. See [Configuration → Prompt caching](configuration.md#prompt-caching).

---

## Streaming

Native LLM streaming (v3.12.0+) means the first tokens appear in the HA conversation UI within milliseconds of the model starting its response — total response time is unchanged, but perceived latency drops significantly.

OpenAI and Anthropic providers are constructed with `streaming=True` so they emit token chunks directly. Other providers use their existing streaming or final-message behavior. The implementation uses LangGraph `astream_events` + the HA ChatLog delta API (requires HA 2026.4.0 or later).

When a chat feature has provider fallbacks configured, HGA keeps fallback retry at the model-call boundary. The LangGraph node invokes the selected chat chain with `ainvoke`, and the conversation layer streams graph events to Home Assistant. HGA intentionally does not expose provider-level `astream` on fallback chat chains, because switching providers after partial token output can produce mixed, misleading responses.

For a deep-dive on the streaming implementation, see [docs/streaming-design.md](streaming-design.md).

---

## Latency

Several techniques reduce latency:

- Specialized smaller helper LLMs run on edge for camera analysis, summarization and, when the Sentinel Model feature is on, Sentinel's own calls.
- Static prompt content is placed upfront to enable cloud provider prompt caching.
- Multi-tool turns execute tool calls concurrently (`asyncio.gather`).
- Streaming means perceived response time is near-instant even when total generation time is longer.
- The STT and TTS entities each reuse one API client (OpenAI or a local OpenAI-compatible server), built on Home Assistant's shared HTTP client by the runtime they share in `core/openai_endpoint.py`. No SSL context is constructed on the event loop between the end of a recording and the start of transcription, back-to-back utterances and replies reuse a pooled connection instead of repeating the TLS handshake, and each request is a single attempt so a wedged speech server costs one timeout, not three.

Typical performance on the [author's reference setup](architecture.md#hardware-reference-setup) (Raspberry Pi 5 + Nvidia 3090 edge server):

| Action | Latency | Remark |
|---|---|---|
| HA intents | < 1 s | e.g. turn on a light; first token streams immediately |
| Analyze camera image | < 3 s | initial request |
| Add automation | < 1 s | |
| Memory operations | < 1 s | |

Your latency will vary based on model provider, model size, network conditions, and hardware.

---

## Tools

The agent has access to HA LLM API tools and the following custom LangChain tools:

| Tool | Purpose |
|---|---|
| `get_and_analyze_camera_image` | Run scene analysis on the image from a camera. Free-form camera names are resolved to real `camera.*` entities — spaces, capitalization, and diacritics are normalized (e.g. "kamera obývák 2" → `camera.kamera_obyvak_2`), and an unknown name returns the list of available cameras so the agent can self-correct |
| `upsert_memory` | Add or update a memory |
| `add_automation` | Create and register a HA automation (available when Schema-first YAML mode is disabled). An automation whose actions reach a critical service is held for PIN confirmation before it is written — see [Critical Action PIN](configuration.md#critical-action-pin). Before either, every entity reference (`entity_id` anywhere; `zone`, `scene`, `at`, `before`, `after`, `above` and `below` in triggers, conditions and steps; `snapshot_entities`, `entities`, `add_entities` and `remove_entities` in a service's data) and every service call in the validated config is checked against Home Assistant (`agent/automation_targets.py`): the Assist API shows the model names, never entity IDs, so a trigger on `binary_sensor.sink_moisture_sensor` derived from "Sink Moisture Sensor" or an action calling the remembered `notify.mobile_app` passes HA's schema validation and installs as an automation that never runs. The tool refuses such a config and returns each missing name with the closest real one, so the model's retry is deterministic: the Assist-exposed entity whose friendly name slugifies to the guess (every one of them when the name is not unique, in any domain), else the closest exposed same-domain id; the configured mobile push service for a missing `notify.*` (never alone, so a guess at a second phone is not steered to the first); a domain's real services otherwise, except for the indirection domains (`script`, `shell_command`, …), which are not enumerated. Suggestions draw only from entities exposed to Assist (a decision recorded in the review of #669); the existence check itself accepts any real entity. Fuzzy lookups are capped per call and the index is built once. Templates, registry IDs, areas, `entity_id: all`, a device action's `device_id`/`type`, opaque payloads (`event_data`, `variables`), any other key inside a service's data (a script's arguments are the script's business) and anything under `enabled: false` are left to Home Assistant; entities the automation creates itself (`scene.create`, `group.set`, its own `automation.<alias>`) count as existing in its actions but not in its triggers or conditions, which must hold before anything is created. A config nested past the step walker's depth cap is refused rather than half-checked. A tool round consisting only of refused `add_automation` calls is a *correction* round (two per turn) and does not consume one of the three action rounds the loop guard allows, so the corrected call the refusal asks for is never the one the guard cuts off; when the guard does fire after a refusal, its message repeats that refusal. The stable system prompt names the configured mobile push service so the model does not spend rounds hunting for it. The camera blueprint's push service is templated, so the configured value is checked before the blueprint is built. The same pass refuses a `state` trigger or condition on a value the entity can never report (`to: wet` on a binary sensor, whose raw state is `on`/`off`; `to: away` on a person, whose raw state is `not_home`), since that automation also installs and never fires |
| `write_yaml_file` | Write YAML to `/config/www/` and return a `/local/...` URL |
| `confirm_sensitive_action` | Confirm and execute a pending critical action with a PIN |
| `alarm_control` | Arm or disarm an alarm control panel with the alarm code |
| `get_camera_history` | Read what the cameras saw over a period: the video analyzer's stored captions (kept 30 days), for one camera or all, the last 24 hours when no period is given. A camera with more captions than fit (40 when one camera is asked for, 15 each when all are, at most 120 in all) is thinned evenly across the period, so a week is covered end to end, and the result gives the full count. Each caption is shown at its first frame's capture time. Captions that sent no notification (usually repeats) and ones with an unknown face are marked. Reads Postgres directly with a 20 s statement timeout; one camera is matched on its whole namespace, so `side` never reads `side_gate` ([#1253](https://github.com/goruck/home-generative-agent/issues/1253)) |
| `get_entity_history` | Query HA database for entity history. Resolves only entities exposed to Assist; a hidden entity answers like a nonexistent one, so its existence is not confirmed |
| `resolve_entity_ids` | Resolve entity IDs from friendly names, areas, labels, and domains |
| ~~`get_current_device_state`~~ | ~~Get the current state of one or more HA devices~~ (deprecated; replaced by native HA GetLiveContext tool) |

On each turn, the most relevant tools are loaded into the agent's prompt via vector similarity search (see [Tool Retrieval](configuration.md#tool-retrieval-rag)). `GetLiveContext` is always injected — even when RAG does not rank it highly — so the model can evaluate any conditional clause or verify entity state before acting (like every candidate, it binds only when it exists for the current turn; see the reconciliation note below). Similarly, `add_automation` is force-injected whenever the message signals automation-creation intent (explicit vocabulary like "automate"/"remind me"/recurring schedules, or an action verb combined with a when/if trigger clause; read-only open-state questions like "check if the garage door is open" suppress the weaker conditional signal, though explicit markers still win) — natural phrasings such as "always turn on X when Y" otherwise rank entity-control tools above it and the agent could not register the automation. The tool also stays bound across short follow-ups ("yes" to an offered modification) while the last few user turns — or the conversation summary, which survives message trimming — contain automation intent or a prior `add_automation` call, since a bare continuation carries no retrieval signal of its own. This injection is skipped in schema-first YAML mode, which handles automations without the tool. Because the index is global while the tool universe is per-request (device-gated Assist tools like the timer intents, dynamically loaded MCP APIs), every turn reconciles the two: live tools missing from the index are indexed inline before retrieval, and index candidates that don't exist for the current turn are filtered out before binding. A simple error recovery mechanism asks the agent to retry a tool call with corrected parameters when it makes a mistake.

`get_entity_history` is bound on every turn, outside the limit: a history question phrased around the device ("when did the mudroom lights turn off today?") ranks entity-control and date/time tools above the history tool. It used to be bound only when English intent patterns matched, which missed other languages ([#902](https://github.com/goruck/home-generative-agent/issues/902)) and English phrasings such as "did anyone open the garage while I was away?". An evaluation on four Ollama models found that binding it on every turn never drew a history call on a command or status question, and did not change their tool choice or response time ([#907](https://github.com/goruck/home-generative-agent/issues/907)). It is read-only, so the cost is its schema in the prompt, about 330 tokens. Ranking skips it, so it never takes one of the limited slots, and excluding it under the tool exclusions still keeps it out. The lookup is pinned to the local tool, because dispatch routes that name to the local implementation. Because the bound tools are a per-turn subset, the system prompt also tells the model so: when a request needs a tool that is not bound, it reports that it could not find a suitable tool and suggests rephrasing, instead of stating that a capability does not exist; the rule does not cover an error or empty result from a tool it called, which the existing retry rule still governs.

`upsert_memory` is bound on every turn too, the same way, when the turn has a memory user: a logged-in user, or a recognized voice linked to a person. So is `list_memories`, which answers "what do you remember about me?". `forget_memory`, which deletes, is bound only when ranking picks it: no evaluation has yet shown that models leave it alone on commands. A request to remember something ("remember that I take my tea without sugar") shares few words with the tool's description, above all in a language other than English, so ranking often left the tool out: a call to it was refused as a tool not bound this turn, and the fact was lost. The three tools are listed in `_ALWAYS_BOUND_LOCAL_TOOLS` in `agent/graph.py`. The memory tool's schema costs about 250 tokens, and `list_memories` adds less. Ranking skips them on such a turn, so they never take one of the limited slots; they reach only the speaking user's own memories, and an exclusion stored for one under `hga_local` in `tool_exclusions` still keeps it out. A turn with no memory user (an unrecognized voice, an automation) runs as `robot`, whose memories everyone shares, so there both memory tools are bound only when ranking picks them, as before. The memory tool's description asks the model to save what the user asks it to remember, and lasting facts or preferences about themselves, but not the request itself or a one-off command or question. A run on Gemma 4 12B over 40 commands and status questions, in English and Russian, found no calls nobody asked for.

Tools the user has marked always-included (see [Always-included tools](configuration.md#always-included-tools)) are appended after retrieval the same way `GetLiveContext` is — outside the limit, reconciled against the live tool universe, and never when the same tool is excluded.

Tools the user has excluded (see [Excluded tools](configuration.md#excluded-tools)) are removed one layer below all of this, on the API instances the conversation entity loads for the turn. Binding, the retrieval fallback set, the live-tool reconciliation above and tool dispatch all read their tool list from those instances, so exclusion is a single deterministic cut rather than a filter each consumer has to remember to apply — an excluded tool is unreachable, not merely unadvertised.

---

## Home-State Snapshot and Network Audit

Sentinel, discovery, baseline collection, and the explain flows all consume one authoritative JSON snapshot of home state built by `snapshot/builder.py`: every entity (with its area and entity-registry `platform`), per-camera activity, derived context (night, occupancy, last motion), and, since schema version 2, a `network` section.

The `network` section is assembled from adapters in `snapshot/network.py`. An adapter is a pure function over inputs read from Home Assistant; the merge step records which adapter provided each field and publishes the result as a `capabilities` list of dotted paths (`network.ha_security.admin_user_count`, `network.posture.router_update_pending`, `network.clients.is_guest`, `network.counter_baselines`, …). Rules declare the capabilities they need and the Sentinel engine skips, and reports on the health sensor, any rule whose home cannot provide them. Nothing scans the network: every fact is derived from what Home Assistant already ingests.

```
HA auth / registries / config flows / Supervisor / http / router integrations
        │
        ▼
snapshot/builder.py ──► snapshot/network.py (adapters + merge) ──► snapshot["network"]
                                                                          │
          ┌───────────────────────────────────────────────────────────────┼───────────────────────────────┐
          ▼                                                               ▼                               ▼
sentinel/rules/ha_*.py, radio_*.py, zwave_*.py,              sentinel/baseline.py              snapshot/discovery_reducer.py
zigbee_*.py, network_*.py, security_device_unavailable.py    (network counters ──►            (pseudonymized network section)
(each declares `requires`)                                    counter_baselines)                          │
          │                                                               │                    discovery ──► network templates
sentinel/engine.py (capability gating, cooldown floors) ◄─────────────────┘                    (sentinel/dynamic_rules.py)
          │
          ├──► notifier ──► notify/actions.py (Trust device) ──► audit
          ├──► sentinel/auth_inventory.py (users, tokens, pseudonymized addresses)
          └──► sentinel/network_inventory.py (radio + router device rows, trust flags, posture memory)

agent/tools.py `audit_home_security` / the `run_network_audit` service ──► the same rules on a fresh snapshot
                                                                          ──► full findings, or a digest when details are kept from the model
```

**Adapters.** Phase 1 ships the `ha_native` adapter (Home Assistant's own attack surface); `snapshot/radio.py` adds the Zigbee, Z-Wave, Bluetooth, and Matter device adapters, `snapshot/upnp.py` the UPnP/IGD adapter (the SSDP discovery cache and the core `upnp` integration's sensors), and `snapshot/router.py` the router adapters: `generic_router_tracker` turns every `device_tracker` with `source_type: router` into a pseudonymized client and asks the device inventory which are new, and `eero` reads the eero integration's network-level switches and sensors as router posture (UPnP, WPA3, guest network, threat blocking, dynamic DNS) and its guest-client and blocked-threat counts as counters. `snapshot/eero.py` is the eero *runtime* adapter: it reads the integration's coordinator objects through an attribute allowlist (a forbidden list of secrets is asserted disjoint from it), so a client is seen the moment eero lists it, without a device tracker, together with its guest flag and today's traffic. The merge dedupes clients by key with the later adapter winning, decides the `network.clients.is_guest` capability after the merge (one source reporting the flag is enough; it is never back-filled from an older source), and keeps the public-IP posture group atomic so a change is never judged against another gateway's sensor. The remaining router and DNS adapters are described in the [network security plan](network-security-plan.md).

**Inventories and memory.** Two private `.storage` files give the change rules something to compare against. `sentinel/auth_inventory.py` holds user ids, admin flags, token ids, client names, and pseudonymized last-used addresses (never a token value or a raw IP). `sentinel/network_inventory.py` holds every paired radio device and every router client under a `source`, each with first and last seen and a trust flag; each source bootstraps silently the first time it is present, a client first seen after that alerts once, and router rows outlive a missed sighting by 30 days because every router integration shares the `router` source. Both inventories commit after dispatch and hold back a change whose alert was not delivered, so a suppressed alert is repeated on a later run. The device inventory file also carries the engine's posture memory: the previous run's public IP and UPnP port-mapping count (with the sensor each came from) and the guest network's last-active day. **Trust device** on a push resolves to the inventory key and is offered only for a finding that names one device; the trust services accept the same keys, so a client without a registry device can still be trusted.

**Baseline counters.** The runtime adapter publishes each connected client's traffic today as `network.client.<key>.data_up_day_bytes` / `data_down_day_bytes` counters next to the network-level counts. The engine offers them to the baseline updater every cycle; the updater writes them on its own loop (no per-counter notices, no weekly rows, 30-day expiry) and the engine fetches their hourly statistics back into the snapshot as `counter_baselines`, granting `network.counter_baselines` only when a reporting device is covered. `network_client_usage_anomaly` compares a device's cumulative figure with what it usually had by this hour and carries a one-day cooldown on a per-device pseudo entity, so one device's alert never hides another's. Per-client sensors the eero integration creates are skipped by the entity baselines so the same figure is not learned twice.

**Discovery.** `snapshot/discovery_reducer.py` hands the discovery model a pseudonymized `network` section (client key, display name, connected and guest flags, `trusted` when false, the boolean posture settings) and the prompt names the three patterns it may propose: `network_client_present_when`, `network_client_absent_when`, and `network_posture_equals`. `sentinel/evidence_paths.py` resolves the cited paths for the normalizer, the semantic keys, and the evaluators in `sentinel/dynamic_rules.py` alike, a candidate that duplicates a built-in posture rule is dropped, and a network finding renders through the same deterministic copy as the built-in network rules.

**On demand.** The chat agent's `audit_home_security` tool and the `run_network_audit` service run the family on a fresh snapshot and report the findings by severity together with the checks that could not run and why. With `sentinel_network_audit_share_details` off the tool returns a digest (counts, severities, fixed titles, coverage notes) and posts the full report as a persistent notification only when a signed-in administrator asked; the switch fails closed.

**Privacy.** A MAC address never enters the snapshot: the adapter replaces it with a per-install HMAC key (`sentinel/pseudonymizer.py`) and a `mac_randomized` flag, token addresses are pseudonymized the same way before anything persists them, and `sentinel/redaction.py` is the matching gate on the way out: every structure about to be rendered into a prompt (a finding's evidence for the explainer, the triage prompt, the reduced discovery snapshot, the `audit_home_security` tool payload) has address-bearing keys dropped, hostnames replaced by manufacturer plus key, embedded MAC/IP addresses replaced by class tokens, and tracker names that are addresses tokenized. The notifier and the service responses keep the real values, because they reach the owner rather than a model.

---

## Hardware Reference Setup

The author's test installation:

- **Home Assistant host:** Raspberry Pi 5 with SSD storage, Zigbee, and LAN connectivity.
- **Edge model server:** Ubuntu-based server with AMD 64-bit 3.4 GHz CPU, Nvidia 3090 GPU, and 64 GB system RAM. Same LAN as the Raspberry Pi.
- Edge models served under Ollama.
