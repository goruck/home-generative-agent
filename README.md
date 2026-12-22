# Home Generative Agent

**Talk to your home.**

[![GitHub Release][releases-shield]][releases]
[![HACS][hacs-shield]][hacs]
[![GitHub Stars][stars-shield]][stars]
[![GitHub Activity][commits-shield]][commits]
[![License][license-shield]](LICENSE)

![Project Maintenance][maintenance-shield]

A [Home Assistant](https://www.home-assistant.io/) integration that brings a generative AI agent into your smart home. Talk to your home, create automations in plain English, analyze camera footage, and get proactive alerts — all powered by your choice of cloud or local LLMs. HGA is a single integration that gives you conversational control over every HA entity, camera understanding with face recognition, long-term semantic memory, and the Sentinel anomaly engine.

![Create an automation](./assets/create_automation.gif)

*Creating an automation in plain English — the agent writes the YAML, registers it, and it shows up in the HA automation editor.*

## Why HGA?

Most AI conversation integrations are prompt passthroughs: they forward your words to an LLM and read back the answer. HGA is a full agent built on LangGraph — it uses tools to control entities, query history, watch cameras, and write real HA automations; it keeps long-term semantic memory in pgvector so it remembers your preferences across conversations; and its Sentinel anomaly engine keeps safety decisions deterministic, with the LLM advising but never actuating. Everything runs against the model provider you choose — including fully local, so no data has to leave your home.

## Features

| Feature | What it does |
| --- | --- |
| **Conversational control** | Talk to your home in natural language. Turn things on, check status, ask questions. |
| **Automation creation** | Describe what you want in chat and the agent writes and registers the HA automation. With the [Critical Action PIN](docs/configuration.md#critical-action-pin) enabled, an automation that would unlock a door or open a garage is held for PIN confirmation before it is installed — same as the direct command. |
| **Camera & image analysis** | Ask the agent what it sees in any camera, or what the cameras saw over the past days. Proactive motion-triggered analysis with anomaly detection. Works with Axis, Ring via ring-mqtt, Reolink, UniFi Protect, and any camera that exposes a motion entity or `recording` state in HA — see [Camera Entities](docs/camera-entities.md) for setup notes (battery Ring cameras need a [snapshot-mode tweak](docs/camera-entities.md#ring-cameras-via-ring-mqtt), or, with Ring Protect, can [analyze the event recording itself](docs/camera-entities.md#ring-cameras-via-ring-mqtt)). |
| **Sentinel anomaly detection** | Deterministic rules watch for security and safety issues (unlocked locks, open entries, unknown people — the unknown-person rules require the face-service) and alert your phone. A built-in [Home Assistant security audit](docs/sentinel.md#home-assistant--network-security) also flags new admin accounts and access tokens, old long-lived tokens, locks exposed to voice assistants, failed logins, exposed add-on ports, public webhooks, offline security devices, unconfigured devices found on the LAN, newly paired Zigbee/Z-Wave/Bluetooth/Matter devices, Z-Wave locks included without S2 security, an open Zigbee2MQTT join window, pending coordinator firmware, UPnP left on at the router (plus public-IP changes and newly opened UPnP port mappings when the core UPnP/IGD integration is set up), and, with any router integration whose trackers report `source_type: router` (FRITZ!Box, UniFi, eero, …), devices that join your network for the first time, with a Trust button when one device joined, plus (with eero) an untrusted device on the guest Wi-Fi while nobody is home, a guest Wi-Fi left on unused, WPA3 off, threat blocking off, dynamic DNS on, and a device moving far more data than usual for the hour (see the [eero setup notes](docs/sentinel.md#home-assistant--network-security) for the three eero settings that matter) — none of the rest needs a router integration. Ask "is my home secure?" and the agent runs the same checks on demand and tells you which ones it could not run. An option keeps the audit's details out of the chat model entirely: the model gets counts and fixed titles, and the full report goes to your Home Assistant notifications. MAC and IP addresses and client hostnames are redacted from everything Sentinel and the audit tool show a language model. Optional LLM-powered triage and rule discovery — covering power, battery, and environmental sensors (temperature, humidity, CO₂, air quality, …). Approved discovery rules can be inspected, deactivated, reactivated, and surgically repaired via HA services. |
| **Face recognition** | Identify people in camera frames and personalize alerts. Only an administrator can enroll a face. |
| **Long-term memory** | Semantic search over past conversations. The agent remembers your preferences and context, per person. Ask it what it remembers or tell it to forget something, and manage everyone's memories from a dashboard card — see [Managing Long-term Memories](docs/configuration.md#managing-long-term-memories). |
| **Internet search & extra tools** | Give the agent web search, Wikipedia, or any other tool through an MCP server or an integration that registers a Home Assistant LLM API (for example [Tools for Assist](https://github.com/skye-harris/llm_intents) with Brave or a self-hosted SearXNG) — see [Internet search](docs/configuration.md#internet-search). |
| **Streaming responses** | First tokens appear word-by-word in the HA conversation UI — no waiting for the full response. |
| **Built-in speech-to-text** | STT provider for Assist pipelines, backed by the OpenAI transcription API or a fully local OpenAI-compatible server — e.g. [Speaches](https://speaches.ai/) running faster-whisper on any machine Home Assistant can reach; it does not have to be the box that serves your LLM — see [STT setup](docs/configuration.md#speech-to-text-stt). |
| **Built-in text-to-speech** | Streaming TTS provider for Assist pipelines — a satellite starts speaking after the agent's first sentence, and can say a short phrase you choose while the agent works — backed by the OpenAI speech API or a local OpenAI-compatible server (one Speaches container can serve both STT and TTS, with Kokoro or piper voices), so the whole voice pipeline can stay on your network — see [TTS setup](docs/configuration.md#text-to-speech-tts). |
| **Cloud and edge models** | Use OpenAI, Gemini, Anthropic, or run everything locally with Ollama or any OpenAI-compatible server. |

## Screenshots

### Camera analysis

![Camera analysis demo](./assets/camera_analysis.gif)

### Long-term memory you can see and manage

![Listing and forgetting a memory](./assets/memory_management.gif)

*Asking the agent what it remembers, then telling it to forget one memory. The memory card above the chat drops from 3 memories to 2. Recorded against a local model on Ollama; the waits for the model are sped up. New in 3.46.0 — see [Managing Long-term Memories](docs/configuration.md#managing-long-term-memories).*

![Semantic memory](./assets/semantic1.png)

### Proactive camera notifications

![Proactive notification](./assets/proactive-notification.png)

### Real-time camera alert mobile device notifications

![camera alert notification](./assets/camera-alert-example-lindo-cat.png)

### Anomaly detection notification

![fridge power notification](./assets/sentinel-fridge-power-notification.png)

## Requirements

| Requirement | Notes |
| --- | --- |
| Home Assistant | 2026.8.0 minimum (3.43.3 and later); 2026.9 (probatio schema core) and 2026.10 supported |
| HACS | Required for the recommended install path; manual install is also supported |
| PostgreSQL with pgvector | Provided as a bundled HA app (step 1 below), or your own server; see [Using your own PostgreSQL](docs/installation.md#using-your-own-postgresql) |
| Model provider | At least one of: OpenAI, Gemini, Anthropic, Ollama, or any OpenAI-compatible server |
| Edge GPU server *(optional)* | Ollama, vLLM, llama.cpp, or LiteLLM for local model serving. Size the GPU for **all** the models one server runs together (chat, camera/summary/Sentinel and embeddings), not the chat model alone: a chat model that nearly fills the GPU makes the others wait or reload, which shows up as timeouts and cloud fallbacks rather than an error. A second Ollama server for the heavy features avoids this ([#1107](https://github.com/goruck/home-generative-agent/issues/1107)) |
| face-service *(optional)* | An external service for face recognition in camera analysis. Also powers Sentinel's unknown-person rules, which never fire unless face recognition is enabled (the `face_recognition` option, off by default) with this service configured |
| Speech-to-text *(optional)* | An OpenAI API key, **or** a local server exposing the OpenAI `/v1/audio/transcriptions` endpoint, such as [Speaches](https://speaches.ai/) serving faster-whisper. The server can run on any machine Home Assistant can reach — it need not be the LLM box. A GPU with about 2 GB of VRAM is recommended for `faster-whisper-large-v3-turbo`; smaller whisper models run on CPU. See [STT setup](docs/configuration.md#speech-to-text-stt) |
| Text-to-speech *(optional)* | An OpenAI API key (speech API), **or** a local server exposing the OpenAI `/v1/audio/speech` endpoint — the same Speaches container can serve both. piper voices synthesize on any CPU; Kokoro needs a modern CPU (AVX2) or a recent GPU. Audio conversion for voice satellites uses the ffmpeg bundled with Home Assistant. See [TTS setup](docs/configuration.md#text-to-speech-tts) |

## Quick Start

Get the basic conversational agent running in seven steps. See the [full installation guide](docs/installation.md) for optional apps (edge models, face recognition, a local speech server).

**1. Install the [PostgreSQL with pgvector](https://github.com/goruck/addon-postgres-pgvector/tree/main/postgres_pgvector) app.**

> **Requires Home Assistant OS or Supervised** (apps are not available on HA Container or Core).

Click the button below to add the repository, then install and configure the app per its [documentation](https://github.com/goruck/addon-postgres-pgvector/blob/main/postgres_pgvector/DOCS.md).

[![Add add-on repository](https://my.home-assistant.io/badges/supervisor_add_addon_repository.svg)](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2Fgoruck%2Faddon-postgres-pgvector)

> If the button doesn't work, add the repository manually: **Settings → Apps → App Store → ⋮ → Repositories**, enter `https://github.com/goruck/addon-postgres-pgvector`, then search for and install `postgres_pgvector`.

**2. Install Home Generative Agent from HACS.**

[![Open in HACS](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=goruck&repository=https%3A%2F%2Fgithub.com%2Fgoruck%2Fhome-generative-agent&category=integration)

**3. Restart Home Assistant.**

**4. Add the integration:** Settings → Devices & Services → Add Integration → search **Home Generative Agent** → complete the initial instruction screen.

**5. Add a Model Provider:** on the integration page click **+ Model Provider**. The first step asks **Edge** or **Cloud** — that choice decides which provider types the next step offers (**Edge** → Ollama, OpenAI Compatible; **Cloud** → OpenAI, Gemini, Anthropic). A provider must exist before you can run Setup. Click **+ Model Provider** again for each additional provider you want — reconfiguring an existing one replaces it in place rather than adding another.

**6. Open the integration page and click + Setup.** Choose a setup mode:
   - **Basic** — enables all features with recommended defaults and creates the database subentry with the default settings if it can connect to them; otherwise its final screen says so and how to add the database. No database prompt appears.
   - **Advanced** — configure each feature individually; includes a database configuration step.

**7. Set as your voice assistant:** Settings → Voice Assistants → select **Home Generative Agent** as the conversation agent.

You can now open the HA Assist panel and start talking to your home.

> **The agent only sees entities that are exposed to Assist.** Home Assistant exposes new entities automatically only for a fixed set: lights, switches, covers, fans, climate, media players, scenes, humidifiers, to-do lists, vacuums and water heaters, binary sensors of class door, window, opening, garage door, lock, motion or presence, and sensors of class temperature, humidity, CO, CO₂, AQI, PM2.5, PM10 or VOC. Everything else stays hidden until you expose it — a leak (`moisture`), smoke, gas, vibration or tamper sensor, a lock, a battery level, a power meter — and the agent will tell you it has no such device even though the entity is right there in Home Assistant. After pairing a new device, open **Settings → Voice assistants → Expose** and expose the entities you want to ask about, then give the device the name and area you will use when asking ("Kitchen Sink Flood Sensor" in "Kitchen"): the agent finds entities by their name and area, so a device still called `Shelly Flood S Gen4 A1B2C3` with no area answers to neither "kitchen" nor "sink". History questions follow the same rule: the agent reads the history only of entities exposed to Assist, so expose a power meter or leak sensor to ask how it behaved yesterday. Sentinel is not affected — its rules read every entity, exposed or not. See [Control Home Assistant (LLM API)](docs/configuration.md#control-home-assistant-llm-api).

**Optional — voice in and out:** click **+ STT Provider** and **+ TTS Provider** on the integration page to add HGA's own speech-to-text and text-to-speech engines (OpenAI, or a local [Speaches](https://speaches.ai/) server on any machine), then select them in your Assist pipeline. See [STT setup](docs/configuration.md#speech-to-text-stt) and [TTS setup](docs/configuration.md#text-to-speech-tts).

**Optional — who is speaking:** on a satellite that recognizes voices, pick its sensor under [Speaker recognition sensors](docs/configuration.md#speaker-recognition-on-voice-satellites), so the agent knows who is talking and each voice keeps its own history.

## Documentation

| Guide | Contents |
| --- | --- |
| [Installation](docs/installation.md) | HACS install, manual install, optional apps (Ollama, face recognition, local speech server for STT/TTS) |
| [Configuration](docs/configuration.md) | Model providers, features, per-model thinking/reasoning & budget, Tool Retrieval (RAG), per-tool exclusions & always-included tools, LLM API, STT and TTS (OpenAI or local, streaming replies, spoken acknowledgement), YAML mode, Critical Action PIN, prompt caching, camera description language & extra VLM instructions, UI languages (en/cs/ru/tr/zh-Hans) |
| [Sentinel](docs/sentinel.md) | Anomaly detection pipeline, built-in rules, the Home Assistant & network security audit (router and eero setup notes), triage, baseline, discovery templates, blueprints, notification quiet hours, services API, health sensor |
| [Camera Entities](docs/camera-entities.md) | Image and sensor entities, dashboards, automations, proactive video analysis, face recognition |
| [Architecture](docs/architecture.md) | LangGraph agent, model tiers, context management, streaming, latency, tools, the home-state snapshot and network audit adapters |
| [Contributing](docs/contributing.md) | Dev setup, Makefile reference, dependency workflow, translations |

## More Examples

### Automation that runs on a schedule

*User asked: "Remind me every 30 minutes if the litter box waste drawer is over 90% full." Agent wrote and registered the automation.*

```yaml
alias: Check Litter Box Waste Drawer
triggers:
  - minutes: /30
    trigger: time_pattern
conditions:
  - condition: numeric_state
    entity_id: sensor.litter_robot_4_waste_drawer
    above: 90
actions:
  - data:
      message: The Litter Box waste drawer is more than 90% full!
    action: notify.notify
```

Before an automation is written, every concrete entity ID and every service call it names is checked against Home Assistant. The agent sees device names, not entity IDs, so a guessed ID such as `binary_sensor.sink_moisture_sensor` or a remembered service such as `notify.mobile_app` is refused with the real one (and the mobile push service you configured) instead of installing an automation that never runs. A trigger on a state the entity can never report (`to: wet` for a moisture sensor, whose real state is `on`) is refused too. Suggestions only ever name entities you have exposed to Assist. Templates, areas, device actions and steps you disabled are left to Home Assistant.

An automation that fires when a leak (`moisture`), smoke, gas, carbon monoxide or `safety` binary sensor turns on (a state trigger with `to: "on"`, the sensor's device trigger, or `moisture.detected` / `air_quality.smoke_detected`, `gas_detected`, `co_detected`) sends its phone notifications (`notify.mobile_app_*`) as **critical alerts**, whatever the model wrote: a critical sound at full volume on iPhone, and the `alarm_stream` channel at high priority on Android. They are not grouped with HGA's other notifications and they sound through Do Not Disturb and Focus modes, by design. A notice for the alarm clearing or the sensor going offline or coming back (a trigger whose `from` or `not_from` leaves out `off`) stays an ordinary push, including the all-clear branch of an automation that handles both and picks the branch by trigger id; an automation that mixes an alarm trigger with others and does not branch on trigger id makes all of its phone notifications critical. Notify groups, `notify.notify`, other notify platforms and automations from a blueprint are left as written, and the agent says so; switch them to a phone's `notify.mobile_app_*` service, in the automation editor or the blueprint, to make them critical. On iPhone, allow **Critical Alerts** for the Home Assistant app (Settings → Notifications → Home Assistant) or they arrive as ordinary pushes. Edit the automation afterwards if you want a quiet one.

![Periodic automation](./assets/cat_automation.png)

### Query entity history

*User asked: "When did the front porch light turn on today?" Agent queried the HA history database and summarized the results.*
![Check light history](./assets/history1.png)

### Energy consumption report

*User asked: "How much energy did the fridge use today?" Agent pulled sensor history and gave a plain-English summary.*
![Fridge energy report](./assets/fridge_energy_1.png)

### Semantic memory across conversations

*User asked in a later conversation: "always prepare the home for my arrival at night" Agent retrieved the relevant context from long-term memory and then built the automation, remembering that the user arrives home around 7:30 PM.*

![Semantic memory 2](./assets/semantic2.png) ![Semantic memory 3](./assets/semantic3.png)

### Ask whether the home is secure

*User asks: "Is my home secure?" The agent runs the [Home Assistant security audit](docs/sentinel.md#home-assistant--network-security) on demand, reports the findings by severity with their suggested fixes, and names the checks it could not run and why (for example, no router integration is installed), instead of claiming they passed.*

### Check a camera for packages

*User asked: "Are there any packages at the front gate?" Agent analyzed the live camera and confirmed two boxes visible.*
![Check for packages](./assets/check-for-boxes.png)

## Community Dashboards

Dashboard recipes shared by users. Have one of your own? Post it in [Discussions](https://github.com/goruck/home-generative-agent/discussions) and it may get featured here.

The recipes below were shared by [@hruba202](https://github.com/hruba202) in [discussion #513](https://github.com/goruck/home-generative-agent/discussions/513) and [issue #538](https://github.com/goruck/home-generative-agent/issues/538). The first two use the excellent [flex-table-card](https://github.com/custom-cards/flex-table-card) (the second also has a compact [entity-attributes-card](https://github.com/custom-cards/entity-attributes-card) variant); the third combines [vertical-stack-in-card](https://github.com/ofekashery/vertical-stack-in-card), entity-attributes-card, and [card-mod](https://github.com/thomasloven/lovelace-card-mod) (all installable from HACS). Replace the example entity IDs with your own; the column names and labels are in Czech from the original install — rename them to taste. The `grid_options` sizing in the flex-table recipes assumes the newer sections dashboard layout with wide sections — trim the `columns:` values to fit your grid (standard sections are 12 columns wide; the older masonry layout ignores `grid_options` entirely).

### Recognized people across cameras

One row per camera, pulling the `recognized_people` sensor attributes into columns.

![Recognized people flex-table dashboard](./assets/community-flex-table-recognized-people.png)

```yaml
type: custom:flex-table-card
title: Rozpoznané osoby
entities:
  include:
    - sensor.kamera_obyvak_1_recognized_people
    - sensor.kamera_obyvak_2_recognized_people
    - sensor.kamera2_recognized_people
    - sensor.kamera3_recognized_people
    - sensor.kamera4_recognized_people
columns:
  - data: name
    name: kamera
  - data: state
    name: osoby
  - data: count
    name: počet
  - data: summary
    name: shrnutí
  - data: last_event
    name: poslední událost
grid_options:
  columns: 30
```

> **Tip:** cameras with no events yet report `null` for `summary` and `last_event` — older flex-table-card releases render that as the `undefined` text visible in the screenshot above; current releases show `n/a`. To substitute your own placeholder, use the column's `modify` option. Two gotchas: quote the expression (its colon otherwise breaks YAML parsing), and current card versions hand `modify` an empty array for missing values, so a plain `x == null` check isn't enough:
>
> ```yaml
>   - data: summary
>     name: shrnutí
>     modify: "Array.isArray(x) || x == null ? '—' : x"
> ```

### Sentinel health at a glance

A two-row grid over the [Sentinel health sensor](docs/sentinel.md#health-sensor), spreading its KPI attributes across columns.

![Sentinel health flex-table dashboard](./assets/community-flex-table-sentinel-health.png)

```yaml
square: false
type: grid
cards:
  - type: custom:flex-table-card
    entities:
      include:
        - sensor.sentinel_health
    columns:
      - data: state
        name: zdraví
      - data: baseline_rules_waiting
        name: bsl_rules_waiting
      - data: last_run_start
        name: l_r_s
      - data: run_duration_ms
        name: doba
      - data: active_rule_count
        name: pravidla aktiv
      - data: triggers_dropped_incoming
        name: t_dropped_incoming
      - data: triggers_ttl_expired
        name: t_ttl_expired
      - data: triggers_dropped_queued
        name: t_d_queued
    grid_options:
      columns: 5
      rows: 1
  - type: custom:flex-table-card
    entities:
      include:
        - sensor.sentinel_health
    columns:
      - data: false_positive_rate_14d
        name: f_p_rate_14d
      - data: baseline_fresh_count
        name: bsl_fresh_count
      - data: baseline_stale_count
        name: bsl_stale_count
      - data: baseline_entity_count
        name: bsl_entity_count
      - data: baseline_rules_waiting
        name: bsl_rules_waiting
      - data: baseline_last_update
        name: bsl_last_update
      - data: findings_count_by_severity
        name: f_c_by_severity
      - data: action_success_rate
        name: a_s_rate
    grid_options:
      columns: 5
      rows: 1
grid_options:
  columns: full
  rows: 3
title: SENTINEL HEALTH
columns: 1
```

> **Tip:** `findings_count_by_severity` is a dictionary attribute (keys `low`/`medium`/`high`), so it renders as `[object Object]` by default. Use the column's `modify` option (same two gotchas as above) to pull out one severity per column, `modify: "Array.isArray(x) || x == null ? '—' : (x.high ?? 0)"`, or render the whole dictionary compactly with `modify: "Array.isArray(x) || x == null ? '—' : JSON.stringify(x)"`.

#### Compact variant

A tighter single-card alternative (shared in [issue #538](https://github.com/goruck/home-generative-agent/issues/538)) that lists a hand-picked subset of the health sensor's attributes — plus `triggers_excluded`, which the flex-table grid above doesn't show — as label/value rows via `entity-attributes-card`:

```yaml
type: custom:entity-attributes-card
heading_name: Sentinel
heading_state: ok
filter:
  include:
    - key: sensor.sentinel_health.triggers_excluded
      name: vyloučená spuštění
    - key: sensor.sentinel_health.baseline_rules_waiting
      name: čekajici pr.
    - key: sensor.sentinel_health.last_run_start
      name: poslední běh
    - key: sensor.sentinel_health.run_duration_ms
      name: doba běhu
    - key: sensor.sentinel_health.active_rule_count
      name: aktivní pravidla
    - key: sensor.sentinel_health.triggers_dropped_incoming
      name: zahozené příchozí t.
    - key: sensor.sentinel_health.triggers_ttl_expired
      name: triggers_ttl_expired
    - key: sensor.sentinel_health.triggers_dropped_queued
      name: zahazované/zařazené tr.
```

> **Tip:** `heading_name` and `heading_state` are static column-header text, not live entity state — the `ok` above stays "ok" even when the health sensor reports `degraded`. `entity-attributes-card` renders attributes only; to show the actual sensor state, keep the flex-table variant's `data: state` column or pair this card with an `entities` row for `sensor.sentinel_health`, as in the per-camera recipe below. Two more quirks: the three `triggers_*` scheduler rows only exist after the first Sentinel run completes, so a fresh install shows five rows until then — warm-up, not dead keys. And the card renders values raw: `last_run_start` appears as a full ISO-8601 timestamp and not-yet-populated attributes as the literal text `None` (the original post's `autoformat: true` is not an `entity-attributes-card` option and is omitted here).

### Per-camera event card

A single-camera card stacking the recognized-people sensor, the last-event image, and the sensor's attributes, with `card_mod` styling on top.

![Per-camera event card](./assets/community-camera-event-card.png)

```yaml
type: custom:vertical-stack-in-card
cards:
  - type: entities
    entities:
      - entity: sensor.kamera_obyvak_2_recognized_people
    show_header_toggle: false
    state_color: true
  - type: picture-entity
    entity: image.kamera_obyvak_2_last_event
    show_name: false
    show_state: false
    tap_action:
      action: none
    hold_action:
      action: none
  - type: custom:entity-attributes-card
    heading_name: []
    heading_state: []
    filter:
      include:
        - key: sensor.kamera_obyvak_2_recognized_people.recognized_people
          name: rozpoznana osoba
        - key: sensor.kamera_obyvak_2_recognized_people.count
          name: počet
        - key: sensor.kamera_obyvak_2_recognized_people.last_event
          name: posledni událost
        - key: sensor.kamera_obyvak_2_recognized_people.summary
          name: shrnutí
card_mod:
  prepend: true
  style: |
    ha-card {
      background: brown;
      --ha-card-background: maroon;
      color: var(--primary-color);
    }
    :host {
      --card-mod-icon: mdi:cctv;
    }
```

> **Tip:** the recognized-people sensor exposes exactly six attributes: `recognized_people`, `count`, `summary`, `last_event`, `latest_path`, and `camera_id`. `entity-attributes-card` silently omits any row whose key doesn't exist, so misspelled keys just disappear from the card. (The version above corrects three rows from the original post accordingly — see the discussion thread. The screenshot predates the correction, so your card will show one more row than pictured: the summary.)

## Contributions are welcome

If you want to contribute to this, please read the [Contribution guidelines](CONTRIBUTING.md).

***

[commits-shield]: https://img.shields.io/github/commit-activity/y/goruck/home-generative-agent.svg?style=for-the-badge
[hacs-shield]: https://img.shields.io/badge/HACS-Default-41BDF5.svg?style=for-the-badge
[hacs]: https://github.com/hacs/integration
[stars-shield]: https://img.shields.io/github/stars/goruck/home-generative-agent.svg?style=for-the-badge
[stars]: https://github.com/goruck/home-generative-agent/stargazers
[commits]: https://github.com/goruck/home-generative-agent/commits/main
[license-shield]: https://img.shields.io/github/license/goruck/home-generative-agent.svg?style=for-the-badge
[maintenance-shield]: https://img.shields.io/badge/maintainer-Lindo%20St%20Angel%20%40goruck-blue.svg?style=for-the-badge
[releases-shield]: https://img.shields.io/github/v/release/goruck/home-generative-agent.svg?style=for-the-badge
[releases]: https://github.com/goruck/home-generative-agent/releases
