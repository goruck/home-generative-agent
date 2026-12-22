# Camera Entities, Dashboards, and Face Recognition

The integration creates image and sensor entities for each configured camera, and provides services for on-demand analysis and proactive video monitoring. Face recognition can optionally identify people in camera frames.

- [Entity Overview](#entity-overview)
- [On-Demand Snapshot Analysis](#on-demand-snapshot-analysis)
- [Proactive Video Analysis](#proactive-video-analysis)
  - [How triggers work by camera type](#how-triggers-work-by-camera-type)
  - [Motion → camera resolution](#motion--camera-resolution)
  - [Notification modes](#notification-modes)
  - [Repeated-scene frame suppression](#repeated-scene-frame-suppression)
  - [Caption deduplication](#caption-deduplication)
  - [VLM quality requirement](#vlm-quality-requirement)
  - [Resource management](#resource-management)
  - [Advanced options](#advanced-options)
- [Lovelace Dashboards](#lovelace-dashboards)
- [Automations](#automations)
- [Events and Signals](#events-and-signals)
- [Face Recognition](#face-recognition)

---

## Entity Overview

For each configured camera the integration registers:

| Entity | ID pattern | Description |
|---|---|---|
| Image | `image.<camera_slug>_last_event` | Most recent snapshot published by the analyzer |
| Sensor | `sensor.<camera_slug>_recognized_people` | People recognized in the last analyzed event (aggregated across the batch's frames) |

A camera added after Home Assistant started, such as a new camera or one whose integration was down at startup, gets both entities as soon as it appears, with no reload ([#972](https://github.com/goruck/home-generative-agent/issues/972)).

**Sensor attributes:**

| Attribute | Description |
|---|---|
| `recognized_people` | Names from face recognition |
| `summary` | AI description of the last event (single frame or batch summary) |
| `latest_path` | Filesystem path of the published image |
| `count` | Number of recognized people |
| `last_event` | Timestamp of the last event |
| `camera_id` | Source camera entity ID |

**Diagnostic sensor:**

`sensor.tool_index_status` (entity category: diagnostic) shows the state of the RAG tool index:

| State | Meaning |
|---|---|
| `indexing` | Embedding in progress — the first full run at startup, or a mid-turn top-up adding newly discovered tools |
| `ready` | Index built; tools retrieved per-turn by semantic search |
| `failed` | Embedding provider unreachable or its model missing; agent falls back to keyword ranking (see [Tool Retrieval](configuration.md#tool-retrieval-rag)) |
| `unknown` | Index state not yet reported |

The `tools_indexed` attribute reports the cumulative number of tools in the index (not the last batch size); `last_updated` records the last successful index update.

> HA needs write access to your snapshots location (default: `/media/snapshots`) and your camera entities must exist in HA (`camera.*`).

---

## On-Demand Snapshot Analysis

The `home_generative_agent.save_and_analyze_snapshot` service captures a fresh snapshot, analyzes it, and publishes it as the latest event.

**Fields:**

| Field | Required | Default | Description |
|---|---|---|---|
| `entity_id` | yes | — | One or more `camera.*` entities |
| `protect_minutes` | no | `30` | Protect the new file from pruning |

**Example (Developer Tools → Actions):**

```yaml
service: home_generative_agent.save_and_analyze_snapshot
target:
  entity_id:
    - camera.frontgate
    - camera.backyard
data:
  protect_minutes: 30
```

**Example button card:**

```yaml
type: button
name: Refresh Frontgate
icon: mdi:camera
tap_action:
  action: call-service
  service: home_generative_agent.save_and_analyze_snapshot
  target:
    entity_id: camera.frontgate
```

**Asking the agent in chat** ("what do you see on the front gate camera?") uses the `get_and_analyze_camera_image` tool instead of this service. The camera name from chat is resolved to a real `camera.*` entity with spaces, capitalization, and diacritics normalized ("kamera obývák 2" finds `camera.kamera_obyvak_2`; non-Latin names such as Cyrillic match too). If two cameras' names collide after normalization the tool refuses to guess, and an unknown name returns the list of available cameras (capped at 25) so the agent can correct itself. Note that resolution and the available-cameras hint consider every `camera.*` entity in Home Assistant, including cameras not exposed to Assist — expose-aware filtering is a tracked TODO. See [Architecture — Tools](architecture.md#tools) for the full tool list.

---

## Proactive Video Analysis

When enabled, the integration watches for motion and recording events and automatically triggers snapshot analysis on the associated camera. Results are stored in the database for use by the agent, and optional notifications are sent to the mobile app.

### How triggers work by camera type

Different camera integrations surface motion in different ways. The video analyzer handles all of them:

#### Axis cameras (VMD-based)

The Axis HA integration creates `binary_sensor.<name>_vmd<N>` entities that pulse briefly when motion is detected. The analyzer listens for these rising edges, starts a snapshot loop at 3-second intervals, and cancels it when the sensor returns to `off`, then flushes the collected frames through the VLM pipeline as a batch.

The `_vmd<N>` suffix is stripped automatically during resolution (e.g. `binary_sensor.frontgate_vmd1` → `camera.frontgate`). The camera entity itself does not need to enter any particular state.

#### Ring cameras via ring-mqtt

The [ring-mqtt add-on](https://github.com/tsightler/ring-mqtt) bridges Ring devices to HA over MQTT. It creates:

- `binary_sensor.<name>_motion` — the doorbell's or camera's own motion sensor. This stays `on` for a configurable duration (10–180 s, default 180 s) then reverts to `off` automatically.
- `camera.<name>_snapshot` — the associated camera entity for snapshots.
- `select.<name>_event_select` — an event-history selector whose `eventId` attribute changes on every Ring event.

The analyzer starts a snapshot loop when `binary_sensor.<name>_motion` goes `on` and cancels it when it goes `off`, collecting frames every 3 seconds across the full motion window before flushing as a batch.

**Battery-powered Ring cameras** (e.g. Ring Battery Doorbell Plus) may not push `binary_sensor.*_motion` promptly or reliably over MQTT. For these, the analyzer also listens for `eventId` changes on `select.<name>_event_select` entities. When the `eventId` changes, the associated camera is resolved (same three-tier lookup as motion sensors) and the same snapshot loop starts. Because ring-mqtt sends no corresponding "event over" signal on this entity, the loop runs for a fixed 30-second window and then flushes the collected frames as a batch; another `eventId` change during the window extends it (total window length is capped at 5 minutes so continuous events cannot defer the flush forever).

Both triggers coexist safely via loop ownership: the window timer only ever ends a loop that `event_select` itself started. If the motion sensor started the loop (or fires `on` while an `event_select` loop is running), the motion sensor owns the lifecycle — the window timer is retired and the loop runs until motion returns to `off`, exactly as before. Retained-state replays are ignored: an `eventId` that appears when the entity leaves `unknown`/`unavailable` (HA startup, MQTT broker reconnect, ring-mqtt add-on restart) carries the *previous* event and does not trigger. No configuration is needed; the `event_select` path is detected automatically.

**Duplicate-frame collapse on battery cameras.** ring-mqtt's snapshot handling is power-aware: in `Interval` mode wired cameras refresh their snapshot image every 30 s but battery cameras only every 600 s, and in `Auto`/`Motion` modes battery cameras are never refreshed at all (see the snapshot-modes note below). A 30-second capture window therefore cannot yield distinct frames on a battery camera — it would batch ~10 identical copies of one frame, each costing a VLM call. To prevent this, the perceptual-hash uniqueness gate is always active for frames captured by a loop the `event_select` path started, regardless of the global uniqueness option (the first frame of each window is always accepted by the gate, so deduplication never leaves a capture window without an analysis). The forced gate persists even when a lagging motion sensor takes over the loop mid-window — the underlying frames still refresh at 600 s at best (or not at all in `Auto`/`Motion` modes) — and is retired when the loop stops. Frames the gate skips are still registered for normal snapshot retention, so duplicates never accumulate on disk. Loops started by a motion sensor keep the opt-in behavior unless an `eventId` arrives while they run — evidence the camera publishes ring-mqtt snapshots — which engages the forced gate for the remainder of that loop.

**Stale-snapshot guard.** The snapshot image of a battery camera can stop updating — either because the interval snapshot silently stalls, or because the camera is in a snapshot mode that never refreshes battery devices (see the snapshot-modes note below) — after which MQTT serves the last retained frame indefinitely (observed in the field at 5 days old). Before every capture, the analyzer checks the snapshot camera's `timestamp` attribute (epoch seconds of the last published frame); if the frame is older than 30 minutes, the capture is skipped and counted as a snapshot failure (escalating from WARNING to ERROR on repeats, as for issue #464) instead of sending days-old imagery to the VLM. The failure is recorded once per staleness episode — not once per 3-second loop iteration — where a changed frozen timestamp counts as a new episode and an ongoing freeze is re-recorded hourly (so a multi-day freeze stays visible in the hourly metrics and the escalation can reach ERROR); the episode clears when a fresh timestamp appears. If the camera is in `Interval` mode and was refreshing before, restarting the ring-mqtt add-on usually restores it; if it is in `Auto` or `Motion` mode, a restart will not help — the mode simply never requests battery snapshots, and the fix is the automation or mode change described below. The guard only applies to cameras with a ring-mqtt `event_select` sibling (matched by naming, the motion→camera override map, or a `select.*_event_select` entity on the same HA device — the same device-registry resolution the trigger path uses for renamed entities): other integrations may publish a `timestamp` attribute with different semantics, and those cameras — as well as any camera whose timestamp is not a plausible current epoch (non-numeric, millisecond-scale, far-future) — are never marked stale.

**Battery cameras and ring-mqtt snapshot modes.** Field testing ([#466](https://github.com/goruck/home-generative-agent/issues/466)) showed that ring-mqtt's `Auto` (default) and `Motion`/`Motion + Ding` snapshot modes never request snapshots from battery cameras — not slowly, but zero requests. In those modes every frame an `event_select` capture window sees is the retained frame from a previous event; the stale-snapshot guard (correctly) rejects it once it exceeds 30 minutes, and events yield no analyzed frames. The camera hardware is not the limit: explicit `Interval` mode refreshes reliably, and the on-demand `button.<name>_take_snapshot` entity returned a fresh frame in roughly 0.2–3 s on the field-tested battery devices (Battery Doorbell Plus, Spotlight Cam — verify on your own hardware, since Ring models differ in whether they can snapshot while a recording is in progress).

For battery Ring cameras, add a per-camera automation that presses the take-snapshot button whenever a new Ring event is published. Because the analyzer's capture window opens on the same `eventId` change, the fresh frame lands early in the window (field-measured 160 ms–3 s depending on model) and a subsequent 3-second capture picks it up. The leftover previous-event frame captured at window open is rejected by the guard when it is over 30 minutes old; when it is younger than that it is still analyzed alongside the fresh frame (or, if the two scenes are nearly identical, the duplicate gate may keep only the earlier one), so a window may describe the previous event's scene as well — a planned refinement (comparing the frame timestamp against the event that opened the window) is tracked in TODOS.md. Note the condition on the trigger: without it, the automation would also fire when the entity returns from `unavailable` carrying its retained `eventId` (HA restart, MQTT broker reconnect, ring-mqtt add-on restart) and wake every battery camera at once — the same retained-replay shape the analyzer itself filters out.

```yaml
triggers:
  - trigger: state
    entity_id: select.front_door_event_select
    attribute: eventId
conditions:
  - condition: template
    value_template: >-
      {{ trigger.from_state is not none
         and trigger.from_state.state not in ['unknown', 'unavailable'] }}
actions:
  - action: button.press
    target:
      entity_id: button.front_door_take_snapshot
```

Two expected side effects worth knowing: on a quiet camera (more than 30 minutes between events) the guard's stale-frame rejection at window open logs one snapshot-failure WARNING per event — that is the guard working as designed, not a sign the automation failed; and the button press wakes the battery camera once per Ring event, which on a very busy street-facing camera adds up (Ring's own motion cooldowns bound the rate — add a throttle condition to the automation if you want fewer wake-ups).

Alternatively, set the camera's snapshot mode to `Interval` in ring-mqtt — the frame then refreshes every 600 s on battery (30 s wired), which bounds staleness below the guard's threshold at the cost of more frequent battery wake-ups.

**Analyzing the event recording instead (Ring Protect).** Neither workaround above yields imagery *of the event*: a snapshot is a single frame taken near the event, and on a battery camera even a fresh one is whatever the camera saw when the button press reached it. With a Ring Protect subscription, ring-mqtt publishes a signed `recordingUrl` attribute on the same `select.<name>_event_select` entity — a download link for the transcoded MP4 of the event — alongside the `eventId`. Field data ([#491](https://github.com/goruck/home-generative-agent/issues/491), n=8 battery-camera events): the URL is present the instant the `eventId` changes and the file is fetchable 0.4–1.1 s later. Turn on **Analyze Ring event recordings** in Global Options and the analyzer downloads the clip when an `eventId` changes, extracts one frame per second with ffmpeg, keeps at most 8 spread evenly across the clip, and analyzes those. Details of how it fits the capture window:

- The clip frames *replace* the snapshots the window had captured before they landed (on a battery camera that is the retained interval snapshot, which predates the event); frames from an earlier recording in the same window are kept. Snapshots the loop captures after that still join the same batch unless they duplicate a displaced one: a battery camera keeps serving the same frozen frame between events, and it must not ride along with the clip as if it were current. The duplicate gate otherwise runs over the clip frames among themselves (a clip of a static scene is mostly identical frames), never against the snapshots they displace, and at least one frame of every recording is always analyzed.
- On battery cameras the clip usually lands a few seconds after the 30 s window would close. A window whose own recording is still downloading therefore holds its flush for up to 20 s, so the event is analyzed — and notified — once, from the clip. If the recording fails or takes longer, the window's snapshots are analyzed as before, and a clip that arrives later still is analyzed as its own batch; a slow download never displaces a later event's evidence.
- The clip had already ended when ring-mqtt published its `eventId`, so frame *N* of a *C*-second clip is stamped *C − N* seconds before the trigger: every clip frame predates the trigger and orders ahead of any snapshot the loop captured afterwards. Frames land in the camera's snapshot folder under the normal `snapshot_<timestamp>_rNN.jpg` names (the suffix is the frame's second within the clip) and are subject to normal retention. A name that is already taken is never overwritten — the stamp is bumped by a second instead.
- The URL is signed when ring-mqtt fetches it (about 15 minutes of validity), so the analyzer never caches it: it re-reads the attribute before every attempt while the entity still names this event. A recording that returns 403/404 is retried with a short backoff for about 15 s before the analyzer gives up and leaves the snapshot window to stand in for it — one WARNING per camera per hour, plus `recording_frames`/`recording_failures`/`replaced_by_recording` counters in the hourly metrics line. A whole ingest is bounded at three minutes; at most three may be in flight per camera (further events in that time are counted as failures, not queued) and two clips decode at once across all cameras.
- Cameras whose `event_select` carries no `recordingUrl` (no Ring Protect, or a Ring plan without recording for that device) keep the snapshot behavior described above; this is logged at DEBUG only, because it is a plan shape, not a failure.
- The clip is downloaded from Ring's CDN, not from the camera, so it never wakes the device or competes with the recording in progress. Because the URL and the event id arrive over MQTT, neither is trusted: the analyzer fetches only `https` URLs whose host is a name (not an address) that resolves to public addresses, follows a redirect only to an `https` target on the same host or a subdomain of it (Ring's signed URL is a transcoding endpoint that answers 302 to a node-specific subdomain of the same host), at most three hops, each vetted the same way, caps the download at 64 MB, decodes at most three minutes of video scaled to 1280 px wide, and never lets the event id near a filesystem path (each ingest works in a temporary `_event_*` folder inside the camera's snapshot folder that is removed afterwards, or swept at the next start if a crash left it behind).
- Requires the `ffmpeg` binary. The official Home Assistant images (HAOS, Container) ship it; on Core installs without it the analyzer logs one WARNING and keeps using snapshots (it re-checks hourly, so installing ffmpeg needs no reload). If you set `ffmpeg_bin` in the ffmpeg integration, that path is used.
- Known limitation: picking an older event on the `select.<name>_event_select` entity changes its `eventId` too, so browsing event history triggers a capture window (pre-existing behavior) and, with this option on, downloads and analyzes that older recording as if it were current.

**Important:** ring-mqtt cameras are resolved using the [device registry](#motion--camera-resolution) rather than name matching. This is necessary because Ring Alarm motion sensors (indoor PIRs) often share a name prefix with the doorbell — e.g. `binary_sensor.front_door_motion` (a wall PIR) and `binary_sensor.front_door_motion_3` (the doorbell). The device registry approach selects the sensor that shares a device entry with the camera, avoiding false bindings to unrelated sensors.

Ring cameras do not expose a `recording` state in HA via ring-mqtt, so the recording-state path described below does not apply.

#### Cameras with recording state (UniFi Protect, generic)

Some integrations (e.g. UniFi Protect) expose cameras that enter a `recording` HA state when an event is detected, without necessarily firing a corresponding `binary_sensor.*` motion event. The analyzer handles this via an event-driven recording loop:

- When a camera enters `recording` state, a snapshot loop starts at 3-second intervals.
- When the camera exits `recording` state, the loop is cancelled and collected frames are flushed as a batch.
- If a `binary_sensor.*` motion event fires for the same camera while a recording loop is already running, the motion event takes ownership — the motion loop's `off` transition then controls the queue flush.

A periodic poll (every 1.5 s) also runs as a safety net for cameras that were already in `recording` state when the integration started (no `state_changed` event fires in that case). It skips any camera already covered by a motion or recording loop.

#### Official Ring HA integration

The official Ring HA integration communicates via the Ring cloud. Camera entities update their `last_video_id` and `video_url` attributes on a 1-minute poll cycle once a recording is ready — they do not enter a `recording` state. Motion binary sensors fire immediately via a Ring WebSocket push and revert after `expires_in` seconds (controlled by Ring's API). The ring-mqtt add-on is generally preferred over the official integration for proactive analysis because it provides more reliable and immediate motion signals.

---

### Motion → camera resolution

When a `binary_sensor.*` motion event (or a `select.*_event_select` `eventId` change) fires, the integration resolves the associated camera using a three-tier lookup:

**Tier 1 — Explicit override map** (checked first)

Configure overrides in **Global Options → Motion sensor → camera overrides**. One pair per line:

```
binary_sensor.front_door_motion_3: camera.front_door_snapshot
binary_sensor.backyard_pir: camera.backyard
```

Use this when automatic resolution picks the wrong camera, or when you want to pin a sensor to a specific camera regardless of other logic. Leave blank to rely on tiers 2 and 3.

The hardcoded `VIDEO_ANALYZER_MOTION_CAMERA_MAP` constant in `const.py` is the code-level fallback if nothing is configured in Global Options.

**Tier 2 — Device registry** (recommended path for most modern integrations)

Finds the `camera.*` entity registered to the same HA device as the motion sensor. This is how Axis, ring-mqtt, and most well-integrated camera systems are resolved. It correctly handles naming collisions — for example, a Ring Alarm wall PIR and a Ring doorbell that share a name prefix are on different HA devices, so only the doorbell's own sensor binds to the doorbell camera.

Returns no result if the sensor has no device link, the device has no camera entities, or the device has more than one camera (ambiguous).

**Tier 3 — Name heuristics** (fallback for integrations without device links)

Applied in order:

1. Direct substitution: `binary_sensor.X` → `camera.X`
2. VMD-suffix strip: `binary_sensor.X_vmd1` → `camera.X`
3. `_motion`-suffix strip: `binary_sensor.X_motion` → `camera.X` or `camera.X_snapshot`

For `select.X_event_select` entities the heuristic strips the `_event_select` suffix instead: `select.X_event_select` → `camera.X` or `camera.X_snapshot`.

If none of the three tiers resolves to an existing camera entity, the motion event is silently ignored for that sensor.

---

### Notification modes

Set in **Global Options → Video analyzer mode**:

| Mode | Behavior |
|---|---|
| `disable` | Video analysis off |
| `notify_on_anomaly` | Notify only for semantically novel scenes (uses caption deduplication) |
| `always_notify` | Notify on every analyzed event |

---

### Repeated-scene frame suppression

When a frame in a batch shows the same static scene as the previous one — no people, no animals, nothing moved — the VLM replies with a short `Scene unchanged.` sentinel instead of re-describing the environment. The analyzer detects the sentinel tolerantly (phrasing variants like "The scene is unchanged." or "Nothing has changed." also count, but stillness-only phrases such as "No activity." never qualify — a newly delivered package is "no activity" yet a changed scene) and drops the frame from the summary input, so multi-frame summaries of quiet events stay anchored on the one real description instead of a stack of near-duplicates.

Safeguards:

- The previous frame's **full description** always remains the comparison anchor — a sentinel never becomes context for later frames, so a slow real change (a package appearing, a car leaving) is still caught against actual scene content.
- If face recognition detects a person ("Unknown Person" or a known name), the frame is kept regardless of the sentinel, so a visitor the VLM missed can never be suppressed.
- A VLM reply that comes back as an error or empty caption is skipped rather than injected into summaries, notifications, or the vector store; if face recognition saw a person on that frame, the frame is kept under a neutral caption ("A person is present; scene analysis unavailable.") so the detection survives the failed analysis. (Frames whose VLM call times out or raises are still excluded from summaries and notifications, but their face-recognition results are kept as evidence for the identity-merge companion guard — see [Batch Identity Consolidation](#batch-identity-consolidation).)

The previous frame's text also serves as motion/direction context for the captioner — but only for motion, never for identity. The captioner is instructed to describe each person from the current image alone and to never introduce someone as "another" or "a different" person relative to the previous frame's text: a single image cannot show whether its person matches the previous description, and captions that invented that distinction were a field-verified source of phantom second people (they also falsely tripped the summary constraint's contrast-cue veto). Wording like "another person" remains legitimate when one image itself shows two or more people at once.

Independently of the sentinel, consecutive frames whose descriptions are identical after normalization (timestamp prefix, case, and whitespace stripped) are merged before summarization in every mode, with face identities from dropped duplicates preserved on the kept frame.

The reference image attached to notifications (and published as the camera's latest event frame) is chosen from the frames that actually fed the summary — preferring a frame where a person was detected (recognized face, or a frame caption affirmatively mentioning a person) — never from dropped sentinel frames. This keeps the image consistent with the notification text even when most of a batch is suppressed as unchanged. (If frame selection ever fails internally, the notification still goes out with the previous middle-of-batch image rather than being dropped.)

Dropped sentinel frames are counted per camera in the `sentinel_dropped` field of the hourly metrics log line and logged at debug level. No configuration is needed; a VLM that never emits the sentinel behaves exactly as before.

---

### Caption deduplication

Active only in `notify_on_anomaly` mode. Repeated low-value notifications are suppressed using two complementary mechanisms:

**Semantic dedup:** The new caption is compared against the camera's stored captions using vector similarity. A match is a stored caption whose score meets or exceeds the similarity threshold (default 0.85).

- A caption that describes a static or empty scene (a parked car, an empty porch) is withheld whenever it has a match, however old, as long as the match is still stored: captions not written for 30 days are deleted (see below).
- A caption that describes a real subject doing something (a person, vehicle, package or animal that walks, arrives, waits and so on) is withheld only when a matching caption was **sent as a notification in the last 30 minutes**. An older caption that matches more closely does not change that: any notified match in the window counts, not only the closest one (up to the 200 most recently notified captions are checked). A scene that continues therefore notifies again once 30 minutes have passed since its last notification, rather than staying quiet for as long as it lasts.
- When face recognition reports an **Unknown Person** anywhere in the batch, the caption is withheld only when the matching notification in the last 30 minutes was itself for a batch with an Unknown Person. A stranger who lingers is deduplicated against their own notification; a resident who walked the same path a minute earlier never silences a stranger, because wording alone cannot tell them apart.
- With the [notification cooldown](#notification-cooldown) on, only a notification that sounded counts. A quiet card update does not withhold a later caption.
- Only the camera's own captions are compared. Each stored caption names its camera ([#706](https://github.com/goruck/home-generative-agent/issues/706)), and the check of notifications in the last 30 minutes reads only that camera's, also when another camera's name starts with this one's (`side` and `side_gate`). The similarity search that finds a match in the first place still reads such cameras together, and a busy one with closer matches can push this camera's out. When that takes every row it returns, and all of them match closely enough to suppress, the 30-minute check runs instead of notifying straight away. A crowded-out match older than 30 minutes is not found, so a scene there can notify once each half hour instead of being withheld. Captions stored before that are given their camera in the background after the update (the first start rewrites each stored caption once); until that finishes the 30-minute check does not see them, so a repeated scene may notify once more. If the comparison cannot be completed (the database or the embedding model does not answer), the notification is sent.

**Stored captions are kept for 30 days** ([#709](https://github.com/goruck/home-generative-agent/issues/709)). Every analyzed batch stores its caption, whether it notified or not, so a scene that keeps recurring always has a recent caption and stays deduplicated. A caption not written for 30 days is deleted with its embedding, every hour, the first time an hour after Home Assistant starts; a scene that has not been seen for that long notifies once more when it returns. The first run after upgrading deletes all older captions in batches of 2,000, pausing between batches.

**Asking about past camera activity** ([#1253](https://github.com/goruck/home-generative-agent/issues/1253)). The stored captions are also what the agent reads when you ask about the past, such as "what did the cameras see this week?" or "was anyone at the front door yesterday?". It can go back as far as the captions are kept, 30 days, and needs the Database to be set up. A busy camera's captions are thinned evenly across the period you ask about, so the answer is drawn from a sample over a long period, not from every caption.

**Lexical fast path:** A 30-minute window suppresses repeated artifact captions (nighttime glare, monochrome blur, empty walkway descriptions) even when the vector score falls below the threshold.

---

### Notification cooldown

Caption deduplication compares wording, and a vision model rarely words the same scene twice the same way: a visitor who lingers at the door, or a camera whose motion sensor re-triggers, can produce several notifications in a minute that all describe one event. The **Camera notification cooldown** (`video_analyzer_notification_cooldown_s`, Global Options, default `0` = off, up to 600 seconds) limits how often one camera makes your phone sound without discarding what the camera saw.

With the cooldown set to N seconds:

- The first notification from a camera sounds as usual and starts a window of N seconds for that camera. Each camera has its own window, and the window has a fixed length: nothing that happens inside it makes it longer.
- Later notifications from that camera inside the window **replace the same notification card quietly**, with the latest description and image.
- With [face recognition](#face-recognition) on, the first **Unknown Person** it reports inside the window still sounds, once, on a new card. That is the only thing that sounds inside a window. What a description says never decides it: wording for a person is open-ended ("a figure", "someone at the door"), and guessing from it would sometimes turn a real alert into a silent one.
- After an Unknown Person notification has sounded, a later notification in the window that does not show an unknown person (an empty porch, a parked car, a recognized resident) does not replace its card. It goes to the window's other card, which also updates quietly: the card the window opened with if the Unknown Person arrived later, otherwise a second card. So a window shows at most two cards per camera: the one that explains the sound, and one with the rest.
- Nothing else changes. Frames are analyzed, `sensor.*_recognized_people` and `image.*_last_event` update, `hga_last_event_frame` fires and the analysis is stored exactly as with the cooldown off.

The cooldown acts only on notifications that pass [caption deduplication](#caption-deduplication) (or on every notification in `always_notify` mode); it does not bring back one that deduplication withheld.

**Requirements and limits**

- **Without face recognition, everything inside a window is a quiet update**, including a person who arrives after a car opened the window. Their description and image still replace the card; the phone does not sound again until the window ends. Choose a window you are comfortable with.
- It works only when notifications go to a single Home Assistant companion-app service (`notify.mobile_app_*`). Any other target is sent every notification as if the cooldown were off, and a warning is logged once. Note that a notify service set in the Sentinel configuration takes precedence over the one in Global Options, for camera notifications too.
- Home Assistant does not report whether a push reached the phone. If the notification that should have sounded is lost on the way (phone offline, push service outage), the ones that follow in the window are still sent quietly. This is why the window is limited to 600 seconds. A window is not started when Home Assistant refuses the notification outright, for example because the notify service no longer exists.
- Verified on iOS. On Android the quiet update relies on the companion app's `alert_once` and has not been verified; if you dismissed the card, Android may sound again when the next update arrives.
- An Unknown Person sounds once per window. A second, different unknown person in the same window is a quiet update, and so is a real stranger who arrives after face recognition misread a resident as Unknown Person (face turned, blur) earlier in that window.
- An unknown face that face recognition does not detect (hood, mask, back to the camera) is a quiet update.
- If two analyses of one camera finish out of order, the card shows whichever finished last.
- Changing any option reloads the integration and clears every open window.

### House notification cooldown

The notification cooldown works one camera at a time, so one real event seen by several cameras (a group walking past the house) still makes each camera's first notification sound, a second or two apart. The **House notification cooldown** (`video_analyzer_house_notification_cooldown_s`, Global Options, default `0` = off, up to 60 seconds) groups those into one sound.

With the house cooldown set to N seconds:

- A camera notification that sounds starts a house window of N seconds, for all cameras. Like a camera window, it has a fixed length.
- A notification from any camera that would sound inside the house window still posts **its own card, quietly**, with that camera's description and image.
- With [face recognition](#face-recognition) on, the first **Unknown Person** inside the house window still sounds, once, whichever camera reports it. One stranger crossing three cameras sounds once. A camera whose Unknown Person was made quiet this way has not used up its own: its first Unknown Person after the house window ends still sounds. A camera's quiet card that shows the stranger is replaced by that camera's next quiet notification, like any quiet card; the card that sounded keeps its image.
- A camera whose notification was made quiet this way starts its camera window, counted from the sound that covered it. Its later notifications replace its card quietly until that window ends. **That is the camera cooldown's length (or N, if longer), not just N**: with a 120-second camera cooldown, a camera made quiet by another camera's sound stays quiet (Unknown Person aside) for up to 120 seconds after that sound.
- It only acts on notifications that would sound. A quiet update of a camera's card does not start or extend a house window.
- It works with the camera cooldown on or off. A camera window is never shorter than the house window: with the camera cooldown at `0` (or below N), each camera uses N for its own window, so the camera that sounded is quiet for N seconds too and its repeats replace its card.

**Choosing N.** The window is measured between the cameras' notification decisions, not between the moments the cameras saw the event. Each camera's clip is analyzed separately, so on slower vision hardware one event can reach the cameras' decisions 10 to 30 seconds apart. Start around 15 seconds: a reporter with a local vision model saw nothing grouped at 5 seconds and every walk-past grouped at 15. If two cameras still both sound for one event, enable debug logging and compare the times of their `notification cooldown:` lines; set N a little above the usual gap. Keep it as short as works, because it is a time window only: nothing compares what the cameras saw, so two separate events on different cameras within N seconds sound once, and a camera made quiet stays quiet for its camera cooldown.

**Limits** (on top of the camera cooldown's):

- It needs a single `notify.mobile_app_*` target, like the camera cooldown.
- Home Assistant does not report whether a push reached the phone. If the notification that sounded is lost on the way, every camera made quiet by it stays quiet for its camera window (up to the larger of the two cooldowns), not only for N seconds.
- Verified on iOS only. A notification made quiet by the house window is a **new** card on that camera, and Android's `alert_once` only quiets updates to a card already showing, so on Android these notifications may still sound.

---

### VLM quality requirement

Semantic deduplication in `notify_on_anomaly` mode depends on the VLM producing **consistent captions** for the same scene. If two snapshots of an unchanged porch are described differently, the similarity score will be low and every event summary will appear novel — resulting in a notification per event.

Small models like `moondream` are too inconsistent for reliable dedup. Use a model with tested caption stability: `gemma3:4b` (the smallest tested option — reproduces the same core scene across repeated captions of identical frames) or a **7B-class vision model** such as `qwen2.5vl:7b`. The default Ollama VLM model is `qwen3.5:9b`.

If you are using `always_notify` mode, VLM consistency affects caption quality but not notification volume.

---

### Resource management

The video pipeline enforces a per-entry semaphore that limits concurrent VLM and summary model calls (default: 1, sequential). Frames that cannot acquire the semaphore within 30 s are dropped. If a chat turn starts while the video pipeline is waiting for the model, it waits briefly for the chat turn to complete before dropping the frame — avoiding GPU contention. The video token budget is intentionally capped (256 tokens for VLM scene descriptions, 128 tokens for summaries).

**Snapshot disk retention.** The analyzer keeps a rolling window of roughly the most recent 200 snapshot files per camera (`VIDEO_ANALYZER_SNAPSHOTS_TO_KEEP`) and deletes the oldest as new ones arrive. Files are registered for retention the moment they are captured, so frames dropped later in the pipeline (VLM errors, summary timeouts, backlog drops) cannot accumulate on disk. On startup, snapshots left over from before a restart are folded into the same retention window as the oldest entries — only files matching the analyzer's own naming pattern (`snapshot_YYYYMMDD_HHMMSS.jpg`) are claimed, so a file with any other name placed in a camera's snapshot folder is never touched. The published `latest.jpg` and images attached to notifications from the last 30 minutes are protected from deletion; because cleanup pauses at a protected file, the on-disk count can temporarily exceed the 200-file budget until protection expires.

---

### Advanced options

**In Global Options** (gear icon on the integration page):

| Option | Default | Description |
|---|---|---|
| `video_analyzer_mode` | `disable` | Notification mode: disable / notify_on_anomaly / always_notify |
| `video_analyzer_uniqueness_enabled` | `false` | Enable perceptual hash (dHash) pre-filter to skip visually identical frames before VLM analysis. **Caveat:** drops near-duplicate snapshots, removing the visual continuity the summary model uses to narrate motion. Only enable if a nearly-static scene generates excessive duplicates and you accept that motion context may be lost. Capture loops driven by a ring-mqtt `event_select` event apply the filter regardless of this setting (see [Ring cameras via ring-mqtt](#ring-cameras-via-ring-mqtt)). |
| `video_analyzer_event_recording_enabled` | `false` | Download the event MP4 from the `recordingUrl` a ring-mqtt `event_select` entity publishes (Ring Protect) and analyze up to 8 frames from it in place of the retained snapshot. Needs ffmpeg. See [Ring cameras via ring-mqtt](#ring-cameras-via-ring-mqtt). |
| `video_analyzer_recording_max_frames` | `8` | How many frames (1 to 8) of one event recording are analyzed, spread evenly from first to last (a single frame is the middle one). Each frame is one camera-model call, so a lower number frees a shared GPU sooner (for example for a voice request) at the cost of seeing less of the event. Does not change the number of notifications: each recording sends at most one. |
| `video_analyzer_notification_cooldown_s` | `0` | Seconds (0 to 600) after a sounding camera notification during which later ones from that camera replace the same card quietly. `0` = off. See [Notification cooldown](#notification-cooldown). |
| `video_analyzer_house_notification_cooldown_s` | `0` | Seconds (0 to 60) after a sounding camera notification during which a notification from any camera posts its card quietly; that camera then stays quiet for its camera cooldown (or the house cooldown, if longer). The first Unknown Person still sounds. `0` = off. Start around 15 s: per-camera analysis can put one event's decisions 10 to 30 s apart. See [House notification cooldown](#house-notification-cooldown). |
| `video_analyzer_motion_camera_map` | *(empty)* | Explicit `binary_sensor: camera` overrides, one per line. Use when automatic resolution picks the wrong camera. |

**With no form field** (see [Options with no form field](configuration.md#global-options) for how to set them):

| Option | Default | Description |
|---|---|---|
| `video_model_semaphore` | `1` | Concurrent video model call limit. Increase only if your server has dedicated GPU headroom. |
| `model_provider_uncontended` | `false` | Bypass all local gates when the model server has dedicated capacity. |

![Video analysis notification example](../assets/video-analysis-screenshot.jpeg)

---

## Lovelace Dashboards

Replace `frontgate` with your camera's slug in all examples below.

> Looking for more ideas? See the community-contributed [flex-table-card recipes](../README.md#community-dashboards) in the README.

**Simple image + summary (two cards per camera):**

```yaml
type: grid
columns: 2
square: false
cards:
  - type: vertical-stack
    cards:
      - type: picture-entity
        entity: image.frontgate_last_event
        show_name: false
        show_state: false
      - type: markdown
        content: |
          **Summary**
          {{ state_attr('image.frontgate_last_event', 'summary') or '—' }}

          **Recognized**
          {% set names = state_attr('image.frontgate_last_event', 'recognized_people') or [] %}
          {{ names | join(', ') if names else 'None' }}
```

**All-cameras grid view:**

```yaml
title: Cameras
path: cameras
cards:
  - type: grid
    columns: 2
    square: false
    cards:
      # Repeat this block for each camera slug
      - type: vertical-stack
        cards:
          - type: picture-entity
            entity: image.frontgate_last_event
            show_name: false
            show_state: false
          - type: markdown
            content: |
              **Summary**
              {{ state_attr('image.frontgate_last_event', 'summary') or '—' }}

              **Recognized**
              {% set names = state_attr('image.frontgate_last_event', 'recognized_people') or [] %}
              {{ names | join(', ') if names else 'None' }}
```

**Overlay text on image:**

```yaml
type: picture-elements
image: /api/image_proxy/image.frontgate_last_event
elements:
  - type: markdown
    content: >
      {% set names = state_attr('image.frontgate_last_event', 'recognized_people') or [] %}
      **{{ names | join(', ') if names else 'None' }}**
    style:
      top: 6%
      left: 50%
      width: 92%
      color: white
      text-shadow: 0 0 6px rgba(0,0,0,0.9)
      transform: translateX(-50%)
  - type: state-label
    entity: image.frontgate_last_event
    attribute: summary
    style:
      bottom: 6%
      left: 50%
      width: 92%
      color: white
      text-shadow: 0 0 6px rgba(0,0,0,0.9)
      transform: translateX(-50%)
```

---

## Automations

**Notify when people are recognized on any camera:**

```yaml
alias: Camera recognized people
mode: parallel
trigger:
  - platform: state
    entity_id:
      - sensor.frontgate_recognized_people
      - sensor.playroomdoor_recognized_people
      - sensor.backyard_recognized_people
condition: []
action:
  - variables:
      ent: "{{ trigger.entity_id }}"
      cam: "{{ state_attr(ent, 'camera_id') }}"
      names: "{{ state_attr(ent, 'recognized_people') or [] }}"
      summary: "{{ state_attr(ent, 'summary') or 'An event occurred.' }}"
      image_entity: "image.{{ cam.split('.')[-1] }}_last_event"
  - service: notify.mobile_app_phone
    data:
      title: "Camera: {{ cam }}"
      message: >
        {{ summary }}
        {% if names %} Recognized: {{ names | join(', ') }}.{% endif %}
      data:
        image: >
          {{ state_attr(image_entity, 'entity_picture') }}
```

---

## Events and Signals

**`hga_last_event_frame`** is fired whenever a new latest frame is published:

```json
{
  "camera_id": "camera.frontgate",
  "summary": "A person approaches the gate...",
  "path": "/media/snapshots/camera_frontgate/snapshot_YYYYMMDD_HHMMSS.jpg",
  "latest": "/media/snapshots/camera_frontgate/_latest/latest.jpg"
}
```

Internal dispatcher signals (most users will not need these directly — platform entities update automatically):

| Signal | Updates |
|---|---|
| `SIGNAL_HGA_NEW_LATEST` | `image.*_last_event` |
| `SIGNAL_HGA_RECOGNIZED` | `sensor.*_recognized_people`, `image.*_last_event` |

---

## Face Recognition

Face recognition requires the optional [face-service](https://github.com/goruck/face-service) external service. See [Installation — Optional Apps](installation.md#optional-apps) for setup.

It also requires the integration's PostgreSQL database: enrolled faces live in a `person_gallery` table there. If the entry has no Database subentry, face recognition is disabled at startup (a repair issue in **Settings → Repairs** says so), and both enrollment paths below refuse with "Face recognition needs a configured database". Run **+ Setup** on the integration page and complete the **Database setup** step to fix it (see [Configuration](configuration.md#basic-setup)).

Only an administrator can enroll a face, by either path below. Recognition trusts every enrolled face, so a non-admin user could otherwise add their own face under a resident's name. Both refuse a non-admin user with "Only an administrator can enroll a face."; the card shows it before any files are picked, and the upload endpoint answers HTTP 403. An automation started by a trigger runs with no user and can still call the action, as with Home Assistant's own admin-only actions: only an admin can write an automation.

### Enroll via Service

**Service:** `home_generative_agent.enroll_person`

```yaml
service: home_generative_agent.enroll_person
data:
  name: "Eva"
  file_path: "/media/faces/eva_face.jpg"
```

The file must be inside Home Assistant's `/media` folder so it is accessible to the integration.

### Enroll via Dashboard Card

HGA loads the card itself. If you added an `/hga-card/...` or `/hga-enroll-card/...` entry under **Settings → Dashboards → Resources**, remove it after updating: a cached copy of the old file can otherwise load first and bring back the old card. Add it to any dashboard:

```yaml
type: custom:hga-enroll-card
title: Enroll Person
endpoint: /api/home_generative_agent/enroll
```

Use the file picker or drag-and-drop to upload one or more images. The card enrolls images that contain a detectable face and skips those that do not. Each image may be at most 10 MiB and a single request may carry at most 25 images; either limit is answered with HTTP 413.

Both enrollment paths refuse reserved identity labels — "Unknown Person", "Indeterminate", "None", or an empty name, in any casing — because the recognition pipeline uses those labels for non-matches (see Batch Identity Consolidation below).

If the integration is not currently loaded (for example mid-reload, or removed without a Home Assistant restart), the upload endpoint responds with HTTP 503 and "Home Generative Agent is not loaded." Load the integration and retry. A reload that lands in the middle of an upload is answered the same way — HTTP 503 with "Enrollment failed; Home Generative Agent may be reloading. Try again." If the face service cannot be reached, answers an HTTP error, or sends a reply that is not readable, the endpoint answers HTTP 502 naming the face service and what went wrong, for example "Could not reach the face service at http://face-api:8000: ConnectError: Connection refused"; fix the face service rather than reloading Home Generative Agent. An image the face service rejects as unreadable, too large or of the wrong type (HTTP 400, 413, 415 or 422) is skipped like one with no face, and the rest are still tried. A database error while saving answers HTTP 503 "Could not save the face of <name> to the database". When an upload stops part way, the reply says how many images were enrolled first and carries `name`, `count` and `skipped`, so a script can retry only the rest. The `enroll_person` action reports the same messages as its error.

A third 503 is **not** transient: when the entry loaded without a Database subentry, the endpoint answers HTTP 503 with `"code": "database_not_configured"` and "Face recognition needs a configured database". Retrying does not help; complete the **Database setup** step under **+ Setup** and reload first. This check runs before the upload body is read, so a large upload against an unconfigured entry is refused immediately.

### Batch Identity Consolidation

Face recognition runs per frame, so one person walking through a camera's view can be recognized in some frames and come back as "Unknown Person" in others (face turned, motion blur, distance). Without correction, the batch would carry two identities for one human and the summary could report a phantom second person ("Nico walks toward the entrance while an unknown person is present nearby").

To prevent this, the video analyzer consolidates identities within each batch before summarization. An "Unknown Person" detection is renamed to the batch's known name only when **all** of the following hold:

- Exactly one known (enrolled) name appears in the batch.
- No single frame contains two or more detected faces — a known person and an unknown in the *same* frame is treated as a genuine companion and is never merged.
- That known person is the unknown face's *nearest* enrolled match in the gallery, at a cosine distance under 0.85 (`VIDEO_ANALYZER_FACE_MERGE_THRESHOLD` in `const.py`). The bound is deliberately looser than the recognition threshold (`FACE_RECOGNITION_THRESHOLD`, 0.7 by default), since the merge only applies when the person is already confirmed present in the batch — but a face that is actually closer to a *different* enrolled person never merges.

If any condition fails, both identities are preserved unchanged. The merged result flows to the summary, notifications, `sensor.*_recognized_people`, and Sentinel evidence. Sentinel's unknown-person rules are unaffected by design: they fire only on a fresh `"Unknown Person"` entry with no enrolled name alongside it, and a merge — which requires a known name already in the list — can only run on batches those rules already suppress as accompanied. Note for custom automations: if you trigger on the literal `"Unknown Person"` string in `sensor.*_recognized_people`, a merged gray-zone face will now appear under the known person's name instead — only faces that fail the strict conditions above keep the `"Unknown Person"` label. Saved face debug crops keep the raw per-frame names so the threshold can be tuned from real data.

Separately from the merge, when the batch's **full** face evidence — every kept frame's post-merge identities plus the raw face hits of frames whose scene analysis failed after recognition succeeded, before any summary frame capping — proves exactly one enrolled person, the summary request tells the summarizer to attribute single-person frames to that person. This stops frames where no face was detectable (back turned, looking down at a phone) from being narrated as a second person alongside the recognized one. The instruction deliberately licenses attribution without denying plurality: a caption that genuinely describes two people — in any wording or language — remains narratable under the normal rules, so its worst-case failure is a mislabeled name, never an erased companion. It is also withheld outright whenever the evidence is short of proof: any unknown or second known face anywhere in the batch, any frame with two detected face boxes (even if one embedding was unreadable), or any frame caption that affirmatively mentions multiple people.
